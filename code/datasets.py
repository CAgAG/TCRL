from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils import get_neighbor_finder


DATASET_WALK_PARAMS = {
    "wikipedia": (3, 3),
    "reddit": (3, 3),
    "mooc": (1, 2),
    "bitcoinalpha": (2, 3),
    "bitcoinotc": (2, 3),
    "amazon": (3, 3),
}


class Data:
    def __init__(self, sources, destinations, timestamps, edge_idxs, labels):
        self.sources = sources
        self.destinations = destinations
        self.timestamps = timestamps
        self.edge_idxs = edge_idxs
        self.labels = labels

    @classmethod
    def from_frame(cls, frame):
        return cls(frame.u.to_numpy(), frame.i.to_numpy(), frame.ts.to_numpy(),
                   frame.idx.to_numpy(), frame.label.to_numpy())


class DygDataset(Dataset):
    def __init__(self, config, split_flag):
        self.config = config
        root = Path(config.dir_data)
        name = config.data_set
        frame = pd.read_csv(root / f"ml_{name}.csv")
        required = {"u", "i", "ts", "idx", "label"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Dataset must contain columns: {sorted(required)}")
        self.chronological = frame.ts.is_monotonic_increasing
        if not self.chronological:
            if config.split_policy == "temporal":
                frame = frame.sort_values("ts", kind="stable").reset_index(drop=True)
            else:
                warnings.warn(
                    "Original split on unordered data is not a valid temporal holdout; "
                    "use --split-policy temporal for timestamp-based evaluation.",
                    stacklevel=2,
                )
        if not frame.label.isin([0, 1]).all():
            raise ValueError("Labels must be binary")
        self.num_nodes = int(max(frame.u.max(), frame.i.max()))
        val_time, test_time = np.quantile(frame.ts, [0.7, 0.85])
        masks = {
            "train": frame.ts <= val_time,
            "valid": (frame.ts > val_time) & (frame.ts <= test_time),
            "test": frame.ts > test_time,
        }
        if split_flag not in masks:
            raise ValueError(f"Unknown split: {split_flag}")
        history = frame.loc[masks["train"]] if split_flag == "train" else frame
        indices = np.flatnonzero(masks[split_flag])
        if config.split_policy == "original" and len(indices):
            selected = frame.iloc[indices[0]:indices[0] + len(indices)]
        else:
            selected = frame.iloc[indices]
        if split_flag == "train" and config.use_processed_data:
            processed = root / "processed" / f"ml_{name}_processed_train.csv"
            selected = pd.read_csv(processed)
            if (selected.ts > val_time).any():
                raise ValueError("Processed training data must precede validation")
            if config.split_policy == "temporal":
                selected = selected.sort_values("ts", kind="stable")
        self.full_data = Data.from_frame(selected)
        self.ngh_finder = get_neighbor_finder(Data.from_frame(history), False, self.num_nodes)
        self.edge_features = np.load(root / f"ml_{name}.npy", mmap_mode="r")
        if self.edge_features.shape[0] == len(frame):
            self.feature_offset = 1
        elif self.edge_features.shape[0] == len(frame) + 1:
            self.feature_offset = 0
        else:
            raise ValueError("Edge feature count does not match the interaction table")
        if frame.idx.min() < 1 or frame.idx.max() > len(frame):
            raise ValueError("Edge indices must be one-based and within the feature table")
        self.edge_dim = self.edge_features.shape[1]

    def neighborhood(self, node, timestamp):
        edges, times, indices = self.ngh_finder.get_temporal_neighbor_all(
            node, timestamp, self.config.n_layer, self.config.n_neighbors
        )
        if len(edges) == 0:
            return (
                torch.tensor([[node, node]], dtype=torch.long),
                torch.zeros((1, self.edge_dim), dtype=torch.float32),
                torch.zeros(1, dtype=torch.float32),
            )
        features = self.edge_features[indices - self.feature_offset].astype(np.float32)
        return (
            torch.from_numpy(edges),
            torch.from_numpy(features),
            torch.from_numpy((timestamp - times).astype(np.float32)),
        )

    def __getitem__(self, item):
        source = self.full_data.sources[item]
        destination = self.full_data.destinations[item]
        timestamp = self.full_data.timestamps[item]
        source_edges, source_features, source_times = self.neighborhood(source, timestamp)
        target_edges, target_features, target_times = self.neighborhood(destination, timestamp)
        return {
            "src_center_node_idx": torch.tensor([source], dtype=torch.long),
            "src_neigh_edge": source_edges,
            "src_edge_feature": source_features,
            "src_edge_to_time": source_times,
            "dst_center_node_idx": torch.tensor([destination], dtype=torch.long),
            "dst_neigh_edge": target_edges,
            "dst_edge_feature": target_features,
            "dst_edge_to_time": target_times,
            "current_time": torch.from_numpy(np.asarray([timestamp])),
            "label": torch.tensor([self.full_data.labels[item]], dtype=torch.float32),
        }

    def __len__(self):
        return len(self.full_data.sources)


class Collate:
    def dyg_collate_fn(self, batch):
        result = {
            "current_time": torch.cat([sample["current_time"] for sample in batch]),
            "labels": torch.cat([sample["label"] for sample in batch]),
        }
        for side in ("src", "dst"):
            result[f"{side}_edge_feat"] = torch.cat([sample[f"{side}_edge_feature"] for sample in batch])
            result[f"{side}_edge_to_time"] = torch.cat([sample[f"{side}_edge_to_time"] for sample in batch])
            result[f"ori_{side}_center_node_idx"] = torch.cat([sample[f"{side}_center_node_idx"] for sample in batch])
            result[f"ori_{side}_neigh_edge"] = torch.cat([sample[f"{side}_neigh_edge"] for sample in batch])
        return result
