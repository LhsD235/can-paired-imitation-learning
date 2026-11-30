"""Freeze the held-out Can evaluation bank and the main experiment settings."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from evaluate_can_bc import initial_states, make_environment


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("can_main"))
    parser.add_argument("--pilot-states", type=Path, default=Path("can_pilot/initial_states.npz"))
    args = parser.parse_args()
    dataset = Path("can_low_dim_v15.hdf5")
    split = Path("can_split.json")
    dataset_hash = sha256(dataset)
    if json.loads(split.read_text(encoding="utf-8"))["dataset_sha256"] != dataset_hash:
        raise ValueError("The split refers to another dataset.")
    with h5py.File(dataset, "r") as file:
        metadata = json.loads(file["data"].attrs["env_args"])
        demo_positions = np.stack([e["obs/object"][0, -7:-4] for e in file["data"].values()])
    with np.load(args.pilot_states, allow_pickle=False) as archive:
        if archive["dataset_sha256"].item() != dataset_hash:
            raise ValueError("The pilot refers to another dataset.")
        pilot_positions = archive["can_positions"]

    seed, count = 20261201, 50
    path = args.directory / "protocol.json"
    bank = args.directory / "initial_states.npz"
    if path.exists() and not bank.is_file():
        raise ValueError("The fixed protocol exists but its bank is missing.")
    env = make_environment(metadata, seed)
    try:
        initial_states(env, bank, seed, count, np.vstack((demo_positions, pilot_positions)), dataset_hash)
    finally:
        env.close()
    protocol = {
        "evaluation_seed": seed,
        "evaluation_states": count,
        "training_seeds": list(range(5)),
        "max_steps": 400,
        "models": list("ABC"),
        "updates": 6000,
        "dataset_sha256": dataset_hash,
        "split_sha256": sha256(split),
        "initial_states_sha256": sha256(bank),
    }
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("The fixed protocol already exists and differs.")
    path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
