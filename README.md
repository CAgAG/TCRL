# TCRL

The implementation for the paper **Temporal-Consistent Representation Learning for Robust Anomaly Detection on Edge Streams**, AAAI 2027.

## Repository Structure

```text
TCRL_code/
  code/
    train.py
    inference.py
    process_data.py
    option.py
    datasets.py
    utils.py
    model/
    modules/
  dataset/
  saved_checkpoints/
  train_log/
  requirements.txt
  README.md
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
