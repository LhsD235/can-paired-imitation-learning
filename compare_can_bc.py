"""Join Can Paired rollout results by seed and initial state."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read_rollouts(path, model, seed):
    results = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            state = row["initial_state_id"]
            if row["model"] != model or int(row["training_seed"]) != seed or state in results:
                raise ValueError(f"Unexpected model, seed, or repeated state in {path}")
            success, steps = int(row["success"]), int(row["steps"])
            if success not in (0, 1) or steps < 1:
                raise ValueError(f"Invalid result for {state} in {path}")
            results[state] = (success, steps)
    if not results:
        raise ValueError(f"No evaluated states in {path}")
    return results


def record_comparisons(directory, prefixes, rows, dataset, selected_state=None):
    import h5py
    from threadpoolctl import threadpool_limits

    from evaluate_can_bc import make_environment, rollout

    summaries = {
        model: json.loads(path.with_name(path.name + "_rollouts.json").read_text())
        for model, path in prefixes.items()
    }
    seed, max_steps = (summaries["B"][key] for key in ("evaluation_seed", "max_steps"))
    if summaries["C"]["evaluation_seed"] != seed or summaries["C"]["max_steps"] != max_steps:
        raise ValueError("B and C must share the evaluation seed and step limit.")
    with np.load(directory / "initial_states.npz", allow_pickle=False) as archive:
        states = archive["states"]
        dataset_hash = archive["dataset_sha256"].item()
        if archive["seed"].item() != seed:
            raise ValueError("Initial-state file has a different seed.")
    initial_states = {f"new_{seed}_{i:03d}": (i, state) for i, state in enumerate(states)}
    if initial_states.keys() != {row["initial_state_id"] for row in rows}:
        raise ValueError("Initial-state file differs from the recorded evaluations.")
    with h5py.File(dataset, "r") as file:
        metadata = json.loads(file["data"].attrs["env_args"])
    checkpoints = {}
    for model, prefix in prefixes.items():
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
            checkpoints[model] = dict(archive)
            if archive["dataset_sha256"].item() != dataset_hash:
                raise ValueError("Checkpoint and evaluation states refer to different datasets.")

    if selected_state is None:
        # Choose the first measured state in every observed outcome category.
        by_outcome = {}
        for row in rows:
            by_outcome.setdefault((row["B_success"], row["C_success"]), row)
        cases = list(by_outcome.values())
    else:
        cases = [row for row in rows if row["initial_state_id"] == selected_state]
        if not cases:
            raise ValueError(f"No measured result for {selected_state}.")
    env = make_environment(metadata, seed)
    try:
        for row in cases:
            outcome = (row["B_success"], row["C_success"])
            state_id = row["initial_state_id"]
            index, initial_state = initial_states[state_id]
            traces = {}
            with threadpool_limits(limits=1):
                for model, checkpoint in checkpoints.items():
                    success, steps, traces[model] = rollout(env, checkpoint, initial_state, max_steps, seed + index)
                    if (int(success), steps) != (row[f"{model}_success"], row[f"{model}_steps"]):
                        raise ValueError(f"{model} video rollout differs from the measured result at {state_id}.")
            path = directory / f"BC_seed{row['training_seed']}_{state_id}_B{outcome[0]}_C{outcome[1]}.mp4"
            save_comparison(env, path, row, traces)
            print(f"Verified paired video: {path}", flush=True)
    finally:
        env.close()


def save_comparison(env, path, row, traces):
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    width, height = 480, 320
    font = ImageFont.load_default(size=17)
    with (
        mujoco.Renderer(env.sim.model._model, height=height, width=width) as renderer,
        imageio.get_writer(path, fps=env.control_freq) as writer,
    ):
        for frame in range(max(map(len, traces.values()))):
            canvas = Image.new("RGB", (2 * width, height + 64), "#151b26")
            draw = ImageDraw.Draw(canvas)
            for column, (model, label) in enumerate((("B", "Constant input"), ("C", "Success-conditioned"))):
                trace = traces[model]
                step = min(frame, len(trace) - 1)
                env.sim.set_state_from_flattened(trace[step])
                env.sim.forward()
                renderer.update_scene(env.sim.data._data, camera="agentview")
                x = column * width
                canvas.paste(Image.fromarray(renderer.render()), (x, 32))
                status = "SUCCESS" if row[f"{model}_success"] else "TIMEOUT"
                footer = f"Step {step} / {len(trace) - 1}"
                if frame >= len(trace) - 1:
                    footer += f"  |  {status}"
                draw.text((x + 10, 5), f"{model}: {label}", font=font, fill="white")
                draw.text((x + 10, height + 37), footer, font=font, fill="white")
            writer.append_data(np.asarray(canvas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("can_pilot"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", type=Path, default=Path("can_low_dim_v15.hdf5"))
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--video-state", help="Render this measured state instead of one per outcome category.")
    args = parser.parse_args()
    prefixes = {model: args.directory / f"{model}_seed{args.seed}" for model in ("B", "C")}
    training = {model: json.loads(path.with_suffix(".json").read_text()) for model, path in prefixes.items()}
    for key in ("seed", "device", "updates", "batch_size", "hidden_layers", "training_steps_in_dataset"):
        if training["B"][key] != training["C"][key]:
            raise ValueError(f"B and C have different training settings for {key}")
    with (
        np.load(prefixes["B"].with_suffix(".npz"), allow_pickle=False) as b,
        np.load(prefixes["C"].with_suffix(".npz"), allow_pickle=False) as c,
    ):
        for key in ("observation_keys", "mean", "scale", "dataset_sha256", "weight_count"):
            if not np.array_equal(b[key], c[key]):
                raise ValueError(f"B and C have different checkpoint inputs for {key}")

    runs = {
        model: read_rollouts(path.with_name(path.name + "_rollouts.csv"), model, args.seed)
        for model, path in prefixes.items()
    }
    if runs["B"].keys() != runs["C"].keys():
        raise ValueError("B and C must use exactly the same initial states.")

    rows = []
    outcomes = Counter()
    for state, (b_success, b_steps) in sorted(runs["B"].items()):
        c_success, c_steps = runs["C"][state]
        outcomes[b_success, c_success] += 1
        rows.append({
            "training_seed": args.seed, "initial_state_id": state,
            "B_success": b_success, "C_success": c_success,
            "B_steps": b_steps, "C_steps": c_steps, "C_minus_B": c_success - b_success,
        })

    count = len(rows)
    b_count = sum(row["B_success"] for row in rows)
    c_count = sum(row["C_success"] for row in rows)
    summary = {
        "training_seed": args.seed,
        "evaluated_initial_states": count,
        "B_successes": b_count,
        "C_successes": c_count,
        "B_success_rate": b_count / count,
        "C_success_rate": c_count / count,
        "C_minus_B_percentage_points": 100 * (c_count - b_count) / count,
        "both_success": outcomes[1, 1],
        "C_only_success": outcomes[0, 1],
        "B_only_success": outcomes[1, 0],
        "both_failure": outcomes[0, 0],
    }
    output = args.directory / f"BC_seed{args.seed}_paired"
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if args.videos or args.video_state:
        record_comparisons(args.directory, prefixes, rows, args.dataset, args.video_state)


if __name__ == "__main__":
    main()
