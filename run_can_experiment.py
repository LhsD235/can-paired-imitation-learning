"""Train and evaluate all model/seed combinations from a fixed Can protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from validate_can_paired import load_robosuite


def check_hash(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{path} differs from the fixed protocol.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("can_main"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--label-zero", action="store_true", help="Evaluate the existing C checkpoints with label 0.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker.")
    directory = args.directory
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    for path, key in (
        (Path("can_low_dim_v15.hdf5"), "dataset_sha256"),
        (Path("can_split.json"), "split_sha256"),
        (directory / "initial_states.npz", "initial_states_sha256"),
    ):
        check_hash(path, protocol[key])

    # robosuite sets MUJOCO_GL during import. Give children the pre-import environment.
    child_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    # Prepare the Windows asset cache before parallel processes try to use it.
    load_robosuite()
    output = directory / "c_label0" if args.label_zero else directory
    output.mkdir(exist_ok=True)

    def run(model_and_seed):
        model, seed = model_and_seed
        prefix = output / f"{model}_seed{seed}"
        checkpoint = directory / f"{prefix.name}.npz"
        evaluate = [
            "evaluate_can_bc.py", "--checkpoint", str(checkpoint),
            "--output", str(output / f"{prefix.name}_rollouts.csv"),
            "--states", str(directory / "initial_states.npz"),
            "--count", str(protocol["evaluation_states"]),
            "--max-steps", str(protocol["max_steps"]),
            "--evaluation-seed", str(protocol["evaluation_seed"]),
            "--diagnostics", str(output / f"{prefix.name}_diagnostics.csv"),
        ]
        commands = [evaluate]
        if args.label_zero:
            evaluate.extend(("--condition-label", "0"))
        else:
            commands.insert(0, [
                "train_can_bc.py", "--model", model, "--seed", str(seed),
                "--updates", str(protocol["updates"]), "--output", str(checkpoint),
            ])
        with prefix.with_suffix(".log").open("w", encoding="utf-8") as log:
            for command in commands:
                subprocess.run(
                    [sys.executable, *command], stdout=log, stderr=subprocess.STDOUT,
                    env=child_env, check=True,
                )
        print(f"Completed {prefix.name}", flush=True)

    models = ["C"] if args.label_zero else protocol["models"]
    if args.label_zero:
        for seed in protocol["training_seeds"]:
            if not (directory / f"C_seed{seed}.npz").is_file():
                raise FileNotFoundError(f"Train C for seed {seed} before running the label-zero comparison.")
    jobs = [(model, seed) for seed in protocol["training_seeds"] for model in models]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(run, jobs))


if __name__ == "__main__":
    main()
