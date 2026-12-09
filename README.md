# TCRL

The implementation for the paper **Temporal-Consistent Representation Learning for Robust Anomaly Detection on Edge Streams**, AAAI 2027.

## Repository Structure

```text
TCRL/
├── code/                         # Source code
│   ├── train.py                  # Training and validation
│   ├── inference.py              # Checkpoint loading and inference
│   ├── process_data.py           # Random-walk training subsampling
│   ├── option.py                 # Dataset settings and arguments
│   ├── datasets.py               # Data loading and batch collation
│   ├── utils.py                  # Temporal neighbors and logging
│   ├── model/
│   │   ├── wllm.py               # TCRL model
│   │   ├── llm_wb.py             # Language-model branch
│   │   ├── llm_prompt.py         # Task and dataset prompts
│   │   ├── cross_attention.py    # Feature-to-token cross-attention
│   │   ├── Qwen_simpled2.py      # Qwen3 attention core
│   │   ├── group_loss.py         # Consistency losses
│   │   ├── history_memory.py     # Historical node buffer
│   │   └── memory_net.py         # Global node memory
│   └── modules/
│       ├── embedding_module.py   # Temporal graph encoder
│       ├── temporal_attention.py # Graph attention layer
│       ├── time_encoding.py      # Time encoding
│       └── utils.py              # Feature and prediction layers
├── dataset/                      # Datasets and processed training data
├── saved_checkpoints/            # Trained weights and Qwen3 backbone
├── train_log/                    # Created during training
├── results/                      # Created during inference
├── requirements.txt              # Dependencies
└── README.md
```

## Installation

```bash
python -m pip install -r requirements.txt
```

The pinned versions reflect our local test environment, not mandatory requirements. Adjust PyTorch and torch-scatter versions to match your platform and CUDA installation.

## Data and Model

Place datasets in `dataset/`, trained checkpoints in `saved_checkpoints/`, and the [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) model and tokenizer in `saved_checkpoints/LLM/Qwen3-0_6B/`.

We use six public CTDG datasets. The datasets, the preprocessed training splits and the Qwen3-0.6B backbone are shipped as one archive, because their combined size is far beyond what git can hold. Download it and extract it at the repository root so that `dataset/` and `saved_checkpoints/` are filled in:

> [Baidu Netdisk link](https://pan.baidu.com/s/1C8lhbGGRAQu7scmjbnl0Hw?pwd=3yp5)

## Usage

Run commands from the repository root.

Prepare training data (skip if processed data is already available):

```bash
python code/process_data.py --dataset wikipedia
```

Train:

```bash
python code/train.py --dataset wikipedia --epochs 20 --device cuda:0
```

Run checkpoint inference:

```bash
python code/inference.py --dataset wikipedia --device cuda:0
python code/inference.py --all --device cuda:0
```

Use `--checkpoint <path>` to select a model, or `--help` for more options. Legacy checkpoints retain their original evaluation protocol. Predictions are saved to `results/`.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{chen2027temporal,
  title     = {Temporal-Consistent Representation Learning for Robust Anomaly Detection on Edge Streams},
  author    = {Aoge Chen and Chao Gao and Xianghua Li and Jiajin Huang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgement

The temporal graph modules (`modules/temporal_attention.py`, `modules/time_encoding.py`, `utils.py`'s `NeighborFinder`) follow the design of [TGAT](https://arxiv.org/abs/2002.07962) and the [TGN](https://github.com/twitter-research/tgn) codebase. The LLM backbone is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). We thank the authors for releasing their code and weights.
