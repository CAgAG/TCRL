import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from datasets import DATASET_WALK_PARAMS
from option import DATASETS, ROOT


def sample_training_graph(frame, walk_length, num_walks, restart_prob, append_num, seed):
    cutoff = np.quantile(frame.ts, 0.7)
    train = frame.loc[frame.ts <= cutoff]
    adjacency = {}
    positive_nodes = set()
    for row in train.itertuples(index=False):
        adjacency.setdefault(row.u, []).append(row.i)
        adjacency.setdefault(row.i, []).append(row.u)
        if row.label == 1:
            positive_nodes.update((row.u, row.i))
    rng = random.Random(seed)
    visited = set(positive_nodes)
    for start in sorted(positive_nodes):
        for _ in range(num_walks):
            current = start
            for _ in range(walk_length):
                if rng.random() < restart_prob:
                    current = start
                elif adjacency.get(current):
                    current = rng.choice(adjacency[current])
                else:
                    break
                visited.add(current)
    mask = (train.u.isin(visited) & train.i.isin(visited)).to_numpy()
    if append_num:
        mask[-append_num:] = True
    return train.loc[mask, ["u", "i", "idx", "label", "ts"]]


def main():
    parser = argparse.ArgumentParser(description="Prepare a training-only random-walk subgraph")
    parser.add_argument("--dataset", choices=DATASETS, default="wikipedia")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--walk-length", type=int)
    parser.add_argument("--num-walks", type=int)
    parser.add_argument("--restart-prob", type=float, default=0.15)
    parser.add_argument("--append-num", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    length, walks = DATASET_WALK_PARAMS[args.dataset]
    length = length if args.walk_length is None else args.walk_length
    walks = walks if args.num_walks is None else args.num_walks
    if length < 0 or walks < 0 or args.append_num < 0 or not 0 <= args.restart_prob <= 1:
        parser.error("Walk counts must be nonnegative and restart probability must be between zero and one")
    destination = args.data_dir / "processed" / f"ml_{args.dataset}_processed_train.csv"
    if destination.exists() and not args.overwrite:
        parser.error("Processed data already exists; use --overwrite only to regenerate it")
    frame = pd.read_csv(args.data_dir / f"ml_{args.dataset}.csv")
    sampled = sample_training_graph(frame, length, walks, args.restart_prob, args.append_num, args.seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(destination, index=False)
    print(f"Saved {len(sampled)} training interactions to {destination}")


if __name__ == "__main__":
    main()
