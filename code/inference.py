import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import Collate, DygDataset
from model.wllm import TCRL
from option import DATASETS, ROOT, RUNS, make_config, runtime_arguments
from utils import set_seed


def load_checkpoint(path, dataset, device, **overrides):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = payload.get("model_state_dict", payload)
    if "memory_pool.memory_gru" not in state:
        raise ValueError("Expected model weights, not a saved prediction file")
    values = dict(payload.get("config", {}))
    saved_dataset = values.pop("data_set", dataset)
    if saved_dataset != dataset:
        raise ValueError(f"Checkpoint dataset is {saved_dataset}, not {dataset}")
    checkpoint_policy = values.get("split_policy", "original")
    values.pop("device", None)
    values.update({key: value for key, value in overrides.items() if value is not None})
    config = make_config(dataset, device, **values)
    config.checkpoint_split_policy = checkpoint_policy
    config.checkpoint_memory_stage = payload.get("memory_stage", "legacy_unspecified")
    config.partial_training = bool(payload.get("partial_training", False))
    config.n_nodes, config.hidden_dim = state["memory_pool.memory_gru"].shape
    config.n_nodes -= 1
    config.input_dim = state["edge_preocess_fn.fc1.weight"].shape[1]
    config.num_tokens = state["llm.trans_layer.weight"].shape[0]
    config.llm_dtype = str(state["llm.trans_layer.weight"].dtype).split(".")[-1]
    config.llm_variant = "attention" if "llm.out_linear2.weight" in state else "projection"
    config.n_layer = len({key.split(".")[2] for key in state if key.startswith("embedding_module.attention_models.")})
    set_seed(config.seed)
    model = TCRL(config).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, config


def compute_metrics(labels, scores):
    if len(labels) == 0:
        raise ValueError("No samples were evaluated")
    if not np.isfinite(scores).all():
        raise ValueError("Inference produced non-finite scores")
    return {
        "samples": int(len(labels)),
        "positives": int(np.count_nonzero(labels)),
        "auroc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "auprc": float(average_precision_score(labels, scores)) if np.any(labels) else None,
    }


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    labels, scores = [], []
    total = len(loader) if max_batches is None else min(max_batches, len(loader))
    for index, sample in enumerate(tqdm(loader, total=total, desc="Inference", mininterval=10)):
        if max_batches is not None and index >= max_batches:
            break
        output = model.infer_forward(sample, device)
        scores.append(output["logits"].sigmoid().cpu().numpy().reshape(-1))
        labels.append(sample["labels"].numpy().reshape(-1))
    if not labels:
        raise ValueError("The selected split is empty")
    return np.concatenate(labels), np.concatenate(scores)


def load_saved_predictions(path):
    safe_types = [
        (np.core.multiarray._reconstruct, "numpy._core.multiarray._reconstruct"),
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
    ]
    with torch.serialization.safe_globals(safe_types):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    return np.asarray(payload["label"]).reshape(-1), np.asarray(payload["nn_out"]).reshape(-1)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_protocol(config, chronological):
    warnings = [
        "Query graphs share nodes across timestamps within each batch; "
        "historical batching can expose earlier predictions to later interactions."
    ]
    if not chronological and config.split_policy == "original":
        warnings.append("Original row slicing on unordered input is not a temporal holdout.")
    if not chronological and config.checkpoint_split_policy == "original":
        warnings.append(
            "Checkpoint weights and memory come from the original unordered-data protocol; "
            "changing test slicing alone cannot remove split contamination."
        )
    if config.partial_training:
        warnings.append("This checkpoint was trained only for a bounded smoke test.")
    return {
        "input_chronological": bool(chronological),
        "evaluated_chronologically": bool(chronological or config.split_policy == "temporal"),
        "checkpoint_split_policy": config.checkpoint_split_policy,
        "checkpoint_memory_stage": config.checkpoint_memory_stage,
        "strict_event_causal": False,
        "within_batch_graph_sharing": True,
        "warnings": warnings,
    }


def run(args, dataset):
    checkpoint = args.checkpoint or ROOT / "saved_checkpoints" / RUNS[dataset]["checkpoint"]
    started = time.perf_counter()
    model, config = load_checkpoint(
        checkpoint, dataset, args.device,
        dir_data=str(args.data_dir.resolve()), llm_dir=str(args.llm_dir.resolve()),
        llm_micro_batch_size=args.llm_micro_batch_size, seed=args.seed,
        num_data_workers=args.num_workers, split_policy=args.split_policy,
    )
    data = DygDataset(config, "test")
    if data.num_nodes != config.n_nodes or data.edge_dim != config.input_dim:
        raise ValueError("Dataset node range or edge feature width is incompatible with the checkpoint")
    print(f"{dataset}: strict load OK; {config.llm_variant}, {config.llm_dtype}, "
          f"batch={config.batch_size}, neighbors={config.n_neighbors}, hidden={config.hidden_dim}", flush=True)
    loader = DataLoader(
        data, batch_size=config.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=Collate().dyg_collate_fn,
    )
    labels, scores = evaluate(model, loader, args.device, args.max_batches)
    complete = len(labels) == len(data)
    result = {
        "dataset": dataset,
        "checkpoint": Path(checkpoint).name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "source": "fresh_checkpoint_inference",
        "complete_test_split": complete,
        "split_policy": config.split_policy,
        "protocol": evaluation_protocol(config, data.chronological),
        "memory_initialization": "saved_checkpoint_memory",
        "config": vars(config),
        "metrics": compute_metrics(labels, scores),
        "elapsed_seconds": time.perf_counter() - started,
        "torch_version": torch.__version__,
        "device": args.device,
    }
    saved_path = Path(checkpoint).with_name(Path(checkpoint).stem + "-label_pred-test.pth")
    if saved_path.exists():
        archived_labels, archived_scores = load_saved_predictions(saved_path)
        archived = {"source": "archived_predictions", "metrics": compute_metrics(archived_labels, archived_scores)}
        if config.split_policy == "original" and np.array_equal(labels, archived_labels[:len(labels)]):
            archived["compared_samples"] = len(labels)
            archived["max_absolute_score_difference"] = float(np.max(np.abs(scores - archived_scores[:len(scores)])))
            archived["mean_absolute_score_difference"] = float(np.mean(np.abs(scores - archived_scores[:len(scores)])))
        else:
            archived["comparison"] = "Sample labels/order do not match; score comparison omitted"
        result["archived_predictions"] = archived
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = Path(checkpoint).stem + ("-partial" if not complete else "") + f"-{config.split_policy}"
    np.savez_compressed(args.output_dir / f"{prefix}.npz", labels=labels, scores=scores, edge_ids=data.full_data.edge_idxs[:len(labels)])
    destination = args.output_dir / f"{prefix}.json"
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": dataset, "complete": complete, **result["metrics"], "report": str(destination)}, indent=2), flush=True)
    del model, loader, data
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main():
    parser = runtime_arguments(argparse.ArgumentParser(description="Restore TCRL checkpoints and evaluate the test split"))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split_policy", choices=("original", "temporal"), help="Inherit checkpoint settings; original for legacy checkpoints")
    parser.add_argument("--max_batches", type=int)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.all and args.checkpoint:
        parser.error("--checkpoint requires a single --dataset")
    if args.threads < 1 or args.llm_micro_batch_size < 1 or args.num_workers < 0:
        parser.error("Threads and micro-batch size must be positive; workers must be nonnegative")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max_batches must be positive")
    torch.set_num_threads(args.threads)
    for name in DATASETS if args.all else [args.dataset]:
        run(args, name)


if __name__ == "__main__":
    main()
