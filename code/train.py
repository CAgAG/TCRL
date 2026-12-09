import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from datasets import Collate, DygDataset
from inference import compute_metrics, evaluate
from model.group_loss import ClusteringConsistencyLoss, GraphConsistencyLoss
from model.wllm import TCRL
from option import ROOT, make_config, runtime_arguments
from utils import logger_config, set_seed


def criterion(prediction, smoothing_weight, cluster_loss, graph_loss):
    logits, labels = prediction["logits"], prediction["con_label"]
    classification = F.binary_cross_entropy_with_logits(logits, labels)
    smooth = F.binary_cross_entropy_with_logits(logits, labels * 0.9 + 0.05)
    source, history = prediction["llm_out_src"], prediction["llm_out_his"]
    clustering = cluster_loss.forward(source, history)
    consistency = graph_loss.forward(source, history)
    return classification + clustering + consistency + smoothing_weight * smooth


def main():
    parser = runtime_arguments(argparse.ArgumentParser(description="Train TCRL with validation-only checkpoint selection"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--lr-step", type=int, default=7)
    parser.add_argument("--lr-gamma", type=float, default=0.005)
    parser.add_argument("--loss-smooth", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--full-training-data", action="store_true")
    parser.add_argument("--split-policy", choices=("original", "temporal"), default="temporal")
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or args.llm_micro_batch_size < 1:
        parser.error("Epochs, threads, and LLM micro-batch size must be positive")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    config = make_config(
        args.dataset, args.device, dir_data=str(args.data_dir.resolve()), llm_dir=str(args.llm_dir.resolve()),
        seed=args.seed, num_data_workers=args.num_workers,
        use_processed_data=not args.full_training_data, split_policy=args.split_policy,
        llm_micro_batch_size=args.llm_micro_batch_size,
    )
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        config.batch_size = args.batch_size
    data = {split: DygDataset(config, split) for split in ("train", "valid", "test")}
    config.n_nodes = data["train"].num_nodes
    config.input_dim = data["train"].edge_dim
    if args.max_batches is not None:
        data = {split: Subset(value, range(min(len(value), args.max_batches * config.batch_size))) for split, value in data.items()}
    loaders = {
        split: DataLoader(value, batch_size=config.batch_size, shuffle=False,
                          num_workers=args.num_workers, collate_fn=Collate().dyg_collate_fn)
        for split, value in data.items()
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = f"tcrl_{args.dataset}_{stamp}" + ("_smoke" if args.max_batches else "")
    logger = logger_config(ROOT / "train_log" / f"{name}.log", name)
    logger.info(vars(config))
    model = TCRL(config).to(args.device)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)
    clustering, consistency = ClusteringConsistencyLoss(), GraphConsistencyLoss()
    best_validation = -float("inf")
    path = ROOT / "saved_checkpoints" / f"{name}.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        model.memory_pool.init_memory()
        model.history_queue.clear()
        losses = []
        for sample in tqdm(loaders["train"], desc=f"Epoch {epoch + 1}", mininterval=10):
            prediction = model.train_forward(sample, args.device)
            loss = criterion(prediction, args.loss_smooth, clustering, consistency)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        labels, scores = evaluate(model, loaders["valid"], args.device)
        metrics = compute_metrics(labels, scores)
        logger.info("epoch=%s loss=%s validation=%s", epoch + 1, np.mean(losses), metrics)
        selection = metrics["auroc"]
        if selection is None:
            if args.max_batches is None:
                raise ValueError("Validation requires both label classes")
            selection = -float(np.mean(losses))
        if selection > best_validation:
            best_validation = selection
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": vars(config),
                "epoch": epoch + 1,
                "validation_metrics": metrics,
                "memory_stage": "post_validation_pre_test",
                "partial_training": args.max_batches is not None,
            }, path)
    checkpoint = torch.load(path, map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    labels, scores = evaluate(model, loaders["test"], args.device)
    logger.info("selected_checkpoint=%s test=%s", path, compute_metrics(labels, scores))
    np.savez_compressed(path.with_suffix(".npz"), labels=labels, scores=scores)


if __name__ == "__main__":
    main()
