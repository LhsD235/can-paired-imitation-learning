"""Train a small CPU behavior-cloning policy on the verified Can Paired split."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits


OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
BATCH_SIZE = 256


def load_partition(episodes, pairs, model):
    observations, actions, labels = [], [], []
    for pair in pairs:
        roles = ("success",) if model == "A" else ("success", "failure")
        for role in roles:
            episode = episodes[pair[role]]
            obs = np.concatenate([episode["obs"][key][:] for key in OBS_KEYS], axis=1)
            observations.append(obs)
            actions.append(episode["actions"][:])
            labels.append(np.full((len(obs), 1), model == "C" and role == "success"))
    return tuple(np.concatenate(parts).astype(np.float32) for parts in (observations, actions, labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("can_low_dim_v15.hdf5"))
    parser.add_argument("--split", type=Path, default=Path("can_split.json"))
    parser.add_argument("--model", choices=("A", "B", "C"), default="A")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.updates < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use at least one update and a seed in [0, 2**32).")

    split = json.loads(args.split.read_text(encoding="utf-8"))
    with args.dataset.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != split["dataset_sha256"]:
            raise ValueError("The dataset does not match the verified split.")
    with h5py.File(args.dataset, "r") as file:
        train_obs, train_actions, train_labels = load_partition(file["data"], split["train"], args.model)
        valid_obs, valid_actions, valid_labels = load_partition(file["data"], split["valid"], args.model)

    mean = train_obs.mean(axis=0)
    scale = train_obs.std(axis=0)
    scale[scale < 1e-6] = 1
    x_train = np.concatenate(((train_obs - mean) / scale, train_labels), axis=1)
    x_valid = np.concatenate(((valid_obs - mean) / scale, valid_labels), axis=1)
    policy = MLPRegressor(
        hidden_layer_sizes=(256, 256), solver="adam", learning_rate_init=0.001,
        batch_size=BATCH_SIZE, shuffle=False, random_state=args.seed,
    )
    rng = np.random.default_rng(args.seed)
    with threadpool_limits(limits=1):
        start = perf_counter()
        for update in range(args.updates):
            indices = rng.integers(len(x_train), size=BATCH_SIZE)
            policy.partial_fit(x_train[indices], train_actions[indices])
            if (update + 1) % 2000 == 0:
                print(f"CPU update {update + 1}/{args.updates}", flush=True)
        training_seconds = perf_counter() - start
        validation_mse = float(np.mean((policy.predict(x_valid) - valid_actions) ** 2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        observation_keys=np.array(OBS_KEYS), mean=mean, scale=scale,
        model=args.model, seed=args.seed, weight_count=len(policy.coefs_),
        dataset_sha256=split["dataset_sha256"],
        **{f"weight_{index}": value for index, value in enumerate(policy.coefs_)},
        **{f"bias_{index}": value for index, value in enumerate(policy.intercepts_)},
    )
    summary = {
        "model": args.model,
        "seed": args.seed,
        "device": "CPU",
        "updates": args.updates,
        "batch_size": BATCH_SIZE,
        "hidden_layers": [256, 256],
        "training_steps_in_dataset": len(x_train),
        "validation_steps_in_dataset": len(x_valid),
        "training_seconds": training_seconds,
        "validation_action_mse": validation_mse,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
