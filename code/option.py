import argparse
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("wikipedia", "reddit", "bitcoinotc", "mooc", "amazon", "bitcoinalpha")
RUNS = {
    "wikipedia": {
        "checkpoint": "re_go_wiki_wikipedia3-wikipedia-0_9023971744419639-node-classification.pth",
        "batch_size": 256, "n_neighbors": 20, "hidden_dim": 256, "num_tokens": 512,
        "llm_variant": "attention", "llm_dtype": "bfloat16",
    },
    "reddit": {
        "checkpoint": "Wg4_redi_reddit6-reddit-0_7315935056059215-node-classification.pth",
        "batch_size": 256, "n_neighbors": 64, "hidden_dim": 64, "num_tokens": 1024,
        "llm_variant": "projection", "llm_dtype": "float32",
    },
    "bitcoinotc": {
        "checkpoint": "W3_bitcoinotc_bitcoinotc15-bitcoinotc-0_784578728648025-node-classification.pth",
        "batch_size": 256, "n_neighbors": 20, "hidden_dim": 256, "num_tokens": 1024,
        "llm_variant": "projection", "llm_dtype": "float32",
    },
    "mooc": {
        "checkpoint": "W1_mooc_mooc13-mooc-0_7843306308759872-node-classification.pth",
        "batch_size": 256, "n_neighbors": 20, "hidden_dim": 256, "num_tokens": 512,
        "llm_variant": "projection", "llm_dtype": "float32",
    },
    "amazon": {
        "checkpoint": "re_go_ama_amazon5-amazon-0_6207611745507862-node-classification.pth",
        "batch_size": 256, "n_neighbors": 20, "hidden_dim": 128, "num_tokens": 1024,
        "llm_variant": "attention", "llm_dtype": "bfloat16",
    },
    "bitcoinalpha": {
        "checkpoint": "re_go_ba_bitcoinalpha0-bitcoinalpha-0_7746560751501465-node-classification.pth",
        "batch_size": 128, "n_neighbors": 20, "hidden_dim": 128, "num_tokens": 512,
        "llm_variant": "attention", "llm_dtype": "bfloat16",
    },
}


TRAINING = {
    "wikipedia": {"save_auc": 0.90, "lr_step": 7, "lr_gamma": 0.005},
    "reddit": {"save_auc": 0.728, "lr_step": 5, "lr_gamma": 0.005},
    "bitcoinotc": {"save_auc": 0.78, "lr_step": 7, "lr_gamma": 0.03},
    "mooc": {"save_auc": 0.78, "lr_step": 7, "lr_gamma": 0.03},
    "amazon": {"save_auc": 0.58, "lr_step": 7, "lr_gamma": 0.005},
    "bitcoinalpha": {"save_auc": 0.77, "lr_step": 7, "lr_gamma": 0.005},
}
LA_TH = 1.38
LB_TH = 0.1462


def make_config(dataset, device="cpu", **overrides):
    values = {
        "data_set": dataset,
        "dir_data": str(ROOT / "dataset"),
        "llm_dir": str(ROOT / "saved_checkpoints" / "LLM" / "Qwen3-0_6B"),
        "device": device,
        "seed": 73,
        "n_nodes": 2000,
        "n_layer": 2,
        "n_heads": 8,
        "input_dim": 4 if dataset == "mooc" else 172,
        "drop_out": None,
        "drop_reverse_flag": True,
        "use_processed_data": True,
        "hqb_len": 5,
        "hsb_len": 3,
        "llm_keep_layers": 3,
        "llm_dim": 1024,
        "llm_micro_batch_size": 16,
        "num_data_workers": 0,
        "split_policy": "original",
    }
    values.update({key: value for key, value in RUNS[dataset].items() if key != "checkpoint"})
    values.update(overrides)
    return argparse.Namespace(**values)


def runtime_arguments(parser):
    parser.add_argument("--dataset", choices=DATASETS, default="wikipedia")
    parser.add_argument("--data_dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--llm_dir", type=Path, default=ROOT / "saved_checkpoints" / "LLM" / "Qwen3-0_6B")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--llm_micro_batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=73)
    return parser
