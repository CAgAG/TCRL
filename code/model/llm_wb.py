from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer

from model.cross_attention import CrossAttention
from model.llm_prompt import amazon_info, bitcoin_info, mooc_info, reddit_info, task_info, wikipedia_info
from model.Qwen_simpled2 import Qwen3AttentionCore


class LLMModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.variant = config.llm_variant
        self.llm_data_type = getattr(torch, config.llm_dtype)
        self.cached_source_embeddings = None
        self.dataset_prompt = {
            "wikipedia": wikipedia_info,
            "reddit": reddit_info,
            "mooc": mooc_info,
            "bitcoinotc": bitcoin_info,
            "bitcoinalpha": bitcoin_info,
            "amazon": amazon_info,
        }[config.data_set]
        directory = Path(config.llm_dir)
        with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as tensors:
            embedding = tensors.get_tensor("model.embed_tokens.weight").to(self.llm_data_type)
            self.llm_input_embeddings = nn.Embedding.from_pretrained(embedding, freeze=True)
            self.word_embeddings = self.llm_input_embeddings.weight
            if self.variant == "attention":
                layers = []
                for index in range(config.llm_keep_layers):
                    layer = Qwen3AttentionCore()
                    state = {
                        name: tensors.get_tensor(f"model.layers.{index}.self_attn.{name}")
                        for name in layer.state_dict()
                    }
                    layer.load_state_dict(state, strict=True)
                    layer.requires_grad_(False)
                    layers.append(layer.to(device=config.device, dtype=self.llm_data_type).eval())
                self.frozen_attention = tuple(layers)
        self.trans_layer = nn.Linear(self.word_embeddings.shape[0], config.num_tokens, bias=False, dtype=self.llm_data_type)
        self.word_linear = nn.Linear(1024, 1024, bias=False, dtype=self.llm_data_type)
        self.x_linear = nn.Linear(config.hidden_dim, 1024, bias=False)
        self.cross_attn = CrossAttention(1024, 1024, 1024, 8, dropout=0.1, data_type=self.llm_data_type)
        if self.variant == "attention":
            self.out_linear2 = nn.Linear(1024, config.hidden_dim, bias=False)
            self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
            self.tokenizer.pad_token = self.tokenizer.eos_token
        elif self.variant == "projection":
            self.out_linear = nn.Sequential(
                nn.Linear(1024, config.hidden_dim, bias=False),
                nn.LayerNorm(config.hidden_dim),
                nn.ReLU(),
                nn.Linear(config.hidden_dim, config.hidden_dim, bias=False),
            )
        else:
            raise ValueError(f"Unsupported LLM variant: {self.variant}")

    def train(self, mode=True):
        self.cached_source_embeddings = None
        return super().train(mode)

    def source_embeddings(self):
        if not self.training and self.cached_source_embeddings is not None:
            return self.cached_source_embeddings
        source = self.trans_layer(self.word_embeddings.T).T
        source = self.word_linear(source)
        if not self.training:
            self.cached_source_embeddings = source.detach()
        return source

    def forward(self, x, source_nodes, dest_nodes, time_list):
        source = self.source_embeddings()
        encoded = self.cross_attn(self.x_linear(x).to(self.llm_data_type), source, source)
        if self.variant == "projection":
            return self.out_linear(encoded.float())
        prompts = [
            generate_prompt(task_info, self.dataset_prompt, time, src, dst)
            for time, src, dst in zip(time_list.cpu().tolist(), source_nodes.cpu().tolist(), dest_nodes.cpu().tolist())
        ]
        tokens = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids
        prompt_embeddings = self.llm_input_embeddings(tokens.to(x.device))
        inputs = torch.cat([prompt_embeddings, encoded], dim=1)
        outputs = []
        with torch.no_grad():
            for chunk in inputs.split(self.config.llm_micro_batch_size):
                for layer in self.frozen_attention:
                    chunk = layer(chunk)
                outputs.append(chunk[:, -x.shape[1]:, :])
        return self.out_linear2(torch.cat(outputs).float())


def generate_prompt(task_prompt, dataset_prompt, event_time, src_node, dst_node):
    return (
        f"<|start_prompt|>Task description: {task_prompt}; "
        f"Data information: {dataset_prompt}.; "
        f"Input information: Timestamp {event_time}, "
        f"Source Node {src_node} is connected to Node {dst_node}<|<end_prompt>|>"
    )
