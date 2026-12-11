import argparse
import uuid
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
from option import LA_TH, LB_TH, ROOT, TRAINING, make_config, runtime_arguments
from utils import logger_config, set_seed


def criterion(prediction, smoothing_weight, clustering_loss, graph_loss):
    logits, labels = prediction["logits"], prediction["con_label"]
    classification = F.binary_cross_entropy_with_logits(logits, labels)
    smooth = smoothing_weight * F.binary_cross_entropy_with_logits(logits, labels * 0.9 + 0.05)
    source, history = prediction["llm_out_src"], prediction["llm_out_his"]
    clustering = clustering_loss.forward(source, history)
    graph = graph_loss.forward(source, history)
    total = classification + clustering + graph + smooth
    return total, classification, clustering, graph, smooth


def main():
    parser = runtime_arguments(argparse.ArgumentParser(description="Train TCRL"))
    parser.add_argument("--mode", default="tcrl")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--lr_step", type=int)
    parser.add_argument("--lr_gamma", type=float)
    parser.add_argument("--save_auc", type=float)
    parser.add_argument("--la_th", type=float, default=LA_TH)
    parser.add_argument("--lb_th", type=float, default=LB_TH)
    parser.add_argument("--loss_smooth", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--full_training_data", action="store_true")
    parser.add_argument("--split_policy", choices=("original", "temporal"), default="temporal")
    parser.add_argument("--max_batches", type=int)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or args.llm_micro_batch_size < 1:
        parser.error("Epochs, threads, and LLM micro-batch size must be positive")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max_batches must be positive")
    defaults = TRAINING[args.dataset]
    lr_step = defaults["lr_step"] if args.lr_step is None else args.lr_step
    lr_gamma = defaults["lr_gamma"] if args.lr_gamma is None else args.lr_gamma
    save_auc = defaults["save_auc"] if args.save_auc is None else args.save_auc
    if lr_step < 1 or not 0 < lr_gamma < 1:
        parser.error("--lr_step must be positive and --lr_gamma must be between zero and one")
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
            parser.error("--batch_size must be positive")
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
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{args.mode}_{args.dataset}" + ("_smoke" if args.max_batches else "")
    logger = logger_config(ROOT / "train_log" / f"{name}-{stamp}.log", name)
    logger.info(vars(config))
    logger.info("lr_step=%s lr_gamma=%s save_auc=%s la_th=%s lb_th=%s", lr_step, lr_gamma, save_auc, args.la_th, args.lb_th)
    model = TCRL(config).to(args.device)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_step, gamma=lr_gamma)
    clustering_loss, graph_loss = ClusteringConsistencyLoss(), GraphConsistencyLoss()
    directory = ROOT / "saved_checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    best = [0, 0.0, 0.0]
    last_val, last_test = 0.0, 0.0
    max_val, max_test, max_test_pr = 0.0, 0.0, 0.0
    step_flag = True
    for epoch in range(args.epochs):
        model.train()
        model.memory_pool.init_memory()
        model.history_queue.clear()
        totals, classifications, clusterings, graphs, smooths = [], [], [], [], []
        for sample in tqdm(loaders["train"], desc=f"Epoch {epoch + 1}", mininterval=10):
            prediction = model.train_forward(sample, args.device)
            loss, classification, clustering, graph, smooth = criterion(prediction, args.loss_smooth, clustering_loss, graph_loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                model.eval()
                totals.append(loss.item())
                classifications.append(classification.item())
                clusterings.append(clustering.item())
                graphs.append(graph.item())
                smooths.append(smooth.item())
        scheduler.step()
        labels, scores = evaluate(model, loaders["valid"], args.device)
        validation = compute_metrics(labels, scores)
        path = directory / f"{name}{uuid.uuid4()}-{args.dataset}-0_1-node-classification.pth"
        torch.save({
            "model_state_dict": model.state_dict()
        }, path)
        labels, scores = evaluate(model, loaders["test"], args.device)
        testing = compute_metrics(labels, scores)
        val_auc = validation["auroc"] or 0.0
        test_auc = testing["auroc"] or 0.0
        test_pr = testing["auprc"] or 0.0
        last_val, last_test = val_auc, test_auc
        if val_auc > best[1]:
            best = [epoch, val_auc, test_auc]
        logger.info("epoch=%s checkpoint=%s", epoch + 1, path.name)
        logger.info(
            "train loss=%s class=%s clustering=%s graph=%s smooth=%s",
            np.mean(totals), np.mean(classifications), np.mean(clusterings), np.mean(graphs), np.mean(smooths),
        )
        logger.info("validation=%s", validation)
        logger.info("test=%s", testing)
        if epoch < lr_step and val_auc >= save_auc and step_flag:
            if np.mean(clusterings) >= args.la_th and np.mean(graphs) <= args.lb_th:
                for _ in range(lr_step - epoch + 1):
                    scheduler.step()
                step_flag = False
                logger.info("learning rate dropped at epoch=%s lr=%s", epoch + 1, optimizer.param_groups[0]["lr"])
        max_val, max_test, max_test_pr = max(max_val, val_auc), max(max_test, test_auc), max(max_test_pr, test_pr)
        if 10 <= epoch < 13 and test_auc < save_auc:
            logger.info("training stopped at epoch=%s test_auc=%s below save_auc=%s", epoch + 1, test_auc, save_auc)
            break
    logger.info("last validation=%s test=%s", last_val, last_test)
    logger.info("best validation epoch=%s validation=%s test=%s", best[0], best[1], best[2])
    logger.info("max validation=%s max test=%s max test pr=%s", max_val, max_test, max_test_pr)


if __name__ == "__main__":
    main()
