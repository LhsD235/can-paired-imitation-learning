"""Create the 80/20 split from the fully verified Can Paired episodes."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import h5py

from validate_can_paired import inspect_dataset


def build_split(dataset_path, validation, seed):
    with h5py.File(dataset_path, "r") as dataset:
        pairs = inspect_dataset(dataset)["pairs"]
        train_mask = {entry.decode("utf-8") for entry in dataset["mask/train"][:]}
        valid_mask = {entry.decode("utf-8") for entry in dataset["mask/valid"][:]}

    expected_labels = {
        episode: label
        for pair in pairs
        for episode, label in ((pair["failure"], 0), (pair["success"], 1))
    }
    replayed = validation["replays"]
    replay_labels = {run["episode"]: int(run["replay_final_success"]) for run in replayed}
    if (
        pairs != validation["pairs"]
        or validation["replay_mismatches"]
        or len(replayed) != len(expected_labels)
        or replay_labels != expected_labels
    ):
        raise ValueError("Run full action replay verification on this dataset before splitting.")
    if train_mask & valid_mask or train_mask | valid_mask != set(expected_labels):
        raise ValueError("Official masks must partition all verified episodes.")

    official_train = []
    official_valid = []
    for index, pair in enumerate(pairs):
        members = {pair["failure"], pair["success"]}
        entry = {
            "initial_state_id": f"pair_{index:03d}",
            "success": pair["success"],
            "failure": pair["failure"],
        }
        if members <= train_mask:
            official_train.append(entry)
        elif members <= valid_mask:
            official_valid.append(entry)
        else:
            raise ValueError(f"Official masks split an initial state: {members}")
    if (len(official_train), len(official_valid)) != (90, 10):
        raise ValueError("Expected the official 90/10 pair split.")

    extra_ids = set(random.Random(seed).sample(range(len(official_train)), 10))
    train = [pair for index, pair in enumerate(official_train) if index not in extra_ids]
    valid = official_valid + [official_train[index] for index in sorted(extra_ids)]
    with dataset_path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "dataset_sha256": sha256,
        "split_seed": seed,
        "strategy": "Retain the 10 official validation pairs; sample 10 of the 90 official training pairs.",
        "train": train,
        "valid": sorted(valid, key=lambda pair: pair["initial_state_id"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("can_low_dim_v15.hdf5"))
    parser.add_argument("--validation", type=Path, default=Path("can_validation.json"))
    parser.add_argument("--output", type=Path, default=Path("can_split.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    validation = json.loads(args.validation.read_text(encoding="utf-8"))
    manifest = build_split(args.dataset, validation, args.seed)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Train: {len(manifest['train'])} pairs; validation: {len(manifest['valid'])} pairs")


if __name__ == "__main__":
    main()
