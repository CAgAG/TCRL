import logging
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def get_neighbor_finder(data, uniform=False, max_node_idx=None):
    if max_node_idx is None:
        max_node_idx = int(max(data.sources.max(), data.destinations.max()))
    adjacency = [[] for _ in range(max_node_idx + 1)]
    for source, target, edge, timestamp in zip(
        data.sources, data.destinations, data.edge_idxs, data.timestamps
    ):
        adjacency[source].append((target, edge, timestamp))
        adjacency[target].append((source, edge, timestamp))
    return NeighborFinder(adjacency, uniform)


class NeighborFinder:
    def __init__(self, adj_list, uniform=False):
        self.uniform = uniform
        self.node_to_neighbors = []
        self.node_to_edge_idxs = []
        self.node_to_edge_timestamps = []
        for neighbors in adj_list:
            neighbors = sorted(neighbors, key=lambda item: item[2])
            self.node_to_neighbors.append(np.asarray([item[0] for item in neighbors], dtype=np.int64))
            self.node_to_edge_idxs.append(np.asarray([item[1] for item in neighbors], dtype=np.int64))
            self.node_to_edge_timestamps.append(np.asarray([item[2] for item in neighbors]))

    def find_before(self, sources, timestamps, n_neighbors, exclude_node):
        nodes, indices, times, edges = [], [], [], []
        for source, timestamp in zip(sources, timestamps):
            end = np.searchsorted(self.node_to_edge_timestamps[source], timestamp)
            neighbors = self.node_to_neighbors[source][:end]
            edge_ids = self.node_to_edge_idxs[source][:end]
            edge_times = self.node_to_edge_timestamps[source][:end]
            mask = ~np.isin(neighbors, exclude_node)
            neighbors, edge_ids, edge_times = neighbors[mask], edge_ids[mask], edge_times[mask]
            count = min(len(neighbors), n_neighbors)
            if count <= 0:
                continue
            selection = np.random.choice(len(neighbors), count, replace=False) if self.uniform else slice(-count, None)
            neighbors, edge_ids, edge_times = neighbors[selection], edge_ids[selection], edge_times[selection]
            nodes.append(neighbors)
            indices.append(edge_ids)
            times.append(edge_times)
            edges.append(np.column_stack((np.full(len(neighbors), source, dtype=np.int64), neighbors)))
        if not nodes:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0), np.empty((0, 2), dtype=np.int64)
        return np.concatenate(nodes), np.concatenate(indices), np.concatenate(times), np.concatenate(edges)

    def get_temporal_neighbor_all(self, source_node, timestamp, n_layer, n_neighbors):
        edge_list, time_list, index_list = [], [], []
        centers, timestamps, excluded = [source_node], [timestamp], []
        for _ in range(n_layer):
            nodes, indices, times, edges = self.find_before(centers, timestamps, n_neighbors, excluded)
            if len(nodes) == 0:
                break
            index_list.append(indices)
            time_list.append(times)
            edge_list.append(edges)
            excluded = centers
            centers = np.unique(nodes).tolist()
            timestamps = [timestamp] * len(centers)
        if not edge_list:
            return np.empty((0, 2), dtype=np.int64), np.empty(0), np.empty(0, dtype=np.int64)
        return np.concatenate(edge_list), np.concatenate(time_list), np.concatenate(index_list)


def logger_config(log_path, logging_name):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(logging_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler())
    return logger
