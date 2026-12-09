import torch

from model.history_memory import HistoryBank
from model.llm_wb import LLMModel
from model.memory_net import GlobalMemory
from modules.embedding_module import GraphAttentionEmbedding
from modules.time_encoding import TimeEncode_NoGrad
from modules.utils import Feat_Process_Layer, MergeLayer_output


class TCRL(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.dims = config.hidden_dim
        self.device = config.device
        self.llm = LLMModel(config)
        self.time_encoder = TimeEncode_NoGrad(self.dims)
        self.embedding_module = GraphAttentionEmbedding(
            time_encoder=self.time_encoder,
            n_layers=config.n_layer,
            node_features_dims=self.dims,
            edge_features_dims=self.dims,
            time_features_dim=self.dims,
            hidden_dim=self.dims,
            n_heads=config.n_heads,
            dropout=config.drop_out,
            config=config,
        )
        self.node_preocess_fn = Feat_Process_Layer(self.dims, self.dims)
        self.edge_preocess_fn = Feat_Process_Layer(config.input_dim, self.dims)
        self.memory_pool = GlobalMemory(config.n_nodes + 1, self.dims, config.device)
        self.affinity_llm_score_src = MergeLayer_output(self.dims * 2, self.dims, drop_out=0.1)
        self.history_sample_b = config.hsb_len
        self.history_queue = HistoryBank(config.batch_size * config.hqb_len, device=config.device)

    def root_embeddings(self, edges, times, features, roots, memory):
        nodes, inverse = torch.unique(edges.reshape(-1), sorted=True, return_inverse=True)
        local_edges = inverse.reshape(-1, 2)
        node_features = self.node_preocess_fn(memory[nodes])
        edge_features = self.edge_preocess_fn(features)
        embeddings = self.embedding_module.compute_embedding(local_edges, times, edge_features, node_features)
        return embeddings[torch.searchsorted(nodes, roots)]

    def encode_batch(self, batch_sample, device):
        sample = {key: value.to(device) for key, value in batch_sample.items() if key != "labels"}
        memory = self.memory_pool.memory_gru.data
        source_nodes = sample["ori_src_center_node_idx"]
        target_nodes = sample["ori_dst_center_node_idx"]
        source_embeddings = self.root_embeddings(
            sample["ori_src_neigh_edge"], sample["src_edge_to_time"],
            sample["src_edge_feat"], source_nodes, memory,
        )
        target_embeddings = self.root_embeddings(
            sample["ori_dst_neigh_edge"], sample["dst_edge_to_time"],
            sample["dst_edge_feat"], target_nodes, memory,
        )
        source_memory = self.memory_pool.get_updated_memory(source_nodes, source_embeddings)
        self.memory_pool.get_updated_memory(target_nodes, target_embeddings)
        return source_embeddings, source_memory, source_nodes, target_nodes, sample["current_time"]

    def train_forward(self, batch_sample, device):
        source_nodes = batch_sample["ori_src_center_node_idx"].to(device)
        batch_size = len(source_nodes)
        self.history_queue.push(source_nodes)
        history = self.memory_pool.memory_gru.data[
            self.history_queue.sample_sequential(self.history_sample_b * batch_size)
        ]
        roots, memory, sources, targets, times = self.encode_batch(batch_sample, device)
        llm_input = [memory.unsqueeze(1)]
        for index in range(self.history_sample_b):
            llm_input.append(history[batch_size * index:batch_size * (index + 1)].unsqueeze(1))
        output = self.llm(torch.cat(llm_input, dim=1), sources, targets, times)
        logits = self.affinity_llm_score_src(torch.cat([roots, output[:, 0, :]], dim=-1))
        self.memory_pool.detach_all()
        return {
            "logits": logits.reshape(-1),
            "llm_out_src": output[:, :1, :],
            "llm_out_his": output[:, 1:, :],
            "con_label": batch_sample["labels"].to(device),
        }

    @torch.no_grad()
    def infer_forward(self, batch_sample, device):
        roots, memory, sources, targets, times = self.encode_batch(batch_sample, device)
        output = self.llm(memory.unsqueeze(1), sources, targets, times)
        logits = self.affinity_llm_score_src(torch.cat([roots, output[:, 0, :]], dim=-1))
        self.memory_pool.detach_all()
        return {"logits": logits.reshape(-1)}
