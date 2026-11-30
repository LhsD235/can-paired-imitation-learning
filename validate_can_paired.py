"""Verify the official robomimic Can Paired v1.5 dataset on CPU."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import h5py
import numpy as np


PAIR_ATOL = 1e-12


def load_robosuite():
    """Load robosuite with the DLL and asset paths expected by its Windows build."""
    if sys.platform == "win32":
        suite = Path(importlib.util.find_spec("robosuite").origin).parent
        mujoco = Path(importlib.util.find_spec("mujoco").origin).parent
        fingerprint = hashlib.sha256(
            f"{suite}|{importlib.metadata.version('robosuite')}|"
            f"{importlib.metadata.version('mujoco')}".encode("utf-8")
        ).hexdigest()[:12]
        runtime = Path(tempfile.gettempdir()) / f"can-paired-runtime-{fingerprint}"
        if not str(runtime).isascii():
            raise RuntimeError("Set TEMP and TMP to an ASCII path for MuJoCo on Windows.")
        # The v1.5.1 Windows binding expects a copy of the official MuJoCo DLL beside it.
        cached_suite = runtime / "robosuite"
        if not (runtime / "ready").exists():
            # Extended-length path syntax also covers deeply nested, unused robot assets.
            long_path_prefix = "\\\\?\\"
            shutil.copytree(
                long_path_prefix + str(suite),
                long_path_prefix + str(cached_suite),
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            shutil.copy2(mujoco / "mujoco.dll", cached_suite / "utils" / "mujoco.dll")
            (runtime / "ready").touch()
        # Keep the import path ASCII so native MuJoCo can open the mesh files.
        sys.path.insert(0, str(runtime))
    import robosuite

    return robosuite


def inspect_dataset(file):
    episodes = file["data"]
    metadata = json.loads(episodes.attrs["env_args"])
    if metadata["env_name"] != "PickPlaceCan" or len(episodes) != 200:
        raise ValueError("Expected 200 PickPlaceCan episodes in the official Can Paired file.")

    first = next(iter(episodes.values()))
    observation_shapes = {name: list(array.shape[1:]) for name, array in first["obs"].items()}
    by_label = {0: [], 1: []}
    starts = {}
    for name, episode in episodes.items():
        actions = episode["actions"][:]
        states = episode["states"][:]
        rewards = episode["rewards"][:]
        dones = episode["dones"][:]
        steps = len(actions)
        if not steps or actions.shape != (steps, 7) or states.shape != (steps, 71):
            raise ValueError(f"Unexpected action or state shape in {name}")
        if rewards.shape != (steps,) or dones.shape != (steps,) or not dones[-1]:
            raise ValueError(f"Missing terminal data in {name}")
        if not np.isin(rewards, (0, 1)).all() or rewards.max() != rewards[-1]:
            raise ValueError(f"Unexpected sparse rewards in {name}")
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError(f"Non-finite state or action in {name}")
        if np.max(np.abs(actions)) > 1.0 + PAIR_ATOL:
            raise ValueError(f"Action outside the recorded controller bounds in {name}")
        if set(episode["obs"]) != set(observation_shapes):
            raise ValueError(f"Inconsistent observation keys in {name}")
        for key, shape in observation_shapes.items():
            values = episode["obs"][key][:]
            if values.shape != (steps, *shape) or not np.isfinite(values).all():
                raise ValueError(f"Invalid observation {key} in {name}")
        starts[name] = states[0]
        by_label[int(rewards[-1])].append(name)

    failures, successes = by_label[0], by_label[1]
    if len(failures) != 100 or len(successes) != 100:
        raise ValueError("Expected 100 failure and 100 success episodes.")
    fail_states = np.stack([starts[name] for name in failures])
    good_states = np.stack([starts[name] for name in successes])
    distances = np.max(np.abs(fail_states[:, None, :] - good_states[None, :, :]), axis=2)
    matches = distances <= PAIR_ATOL
    if not (np.all(matches.sum(axis=0) == 1) and np.all(matches.sum(axis=1) == 1)):
        raise ValueError("Initial states do not define a unique one-to-one matching.")
    pairs = [
        {
            "failure": failures[row],
            "success": successes[col],
            "max_initial_state_difference": float(distances[row, col]),
        }
        for row, col in np.argwhere(matches)
    ]
    masks = {
        key: {name.decode("utf-8") for name in names[:]}
        for key, names in file.get("mask", {}).items()
    }
    train, valid = masks.get("train", set()), masks.get("valid", set())
    split_pairs = sum(
        (p["failure"] in train and p["success"] in valid)
        or (p["success"] in train and p["failure"] in valid)
        for p in pairs
    )
    return {
        "environment": metadata,
        "observation_shapes": observation_shapes,
        "action_shape": [7],
        "episode_counts": {"failure": len(failures), "success": len(successes)},
        "pair_atol": PAIR_ATOL,
        "exact_pair_count": int(np.count_nonzero(distances == 0)),
        "nearest_nonmatch_difference": float(distances[~matches].min()),
        "source_mask_sizes": {key: len(values) for key, values in masks.items()},
        "pairs_split_across_source_masks": split_pairs,
        "pairs": pairs,
    }


def replay(env, name, episode, video_dir):
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(episode.attrs["model_file"]))
    env.sim.reset()
    env.sim.set_state_from_flattened(episode["states"][0])
    env.sim.forward()
    initial = env._get_observations(force_update=True)
    errors = {}
    for key, stored in episode["obs"].items():
        live_key = "object-state" if key == "object" else key
        if live_key not in initial:
            raise ValueError(f"Environment is missing observation {live_key}")
        errors[key] = float(np.max(np.abs(stored[0] - initial[live_key])))

    renderer = writer = None
    if video_dir is not None:
        import imageio.v2 as imageio
        import mujoco

        video_dir.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(env.sim.model._model, height=480, width=640)
        writer = imageio.get_writer(video_dir / f"{name}.mp4", fps=env.control_freq)

    first_success_step = None
    try:
        for step, action in enumerate(episode["actions"], start=1):
            if renderer is not None:
                renderer.update_scene(env.sim.data._data, camera="agentview")
                writer.append_data(renderer.render())
            env.step(action)
            success = bool(env._check_success())
            if success and first_success_step is None:
                first_success_step = step
        if renderer is not None:
            renderer.update_scene(env.sim.data._data, camera="agentview")
            writer.append_data(renderer.render())
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    return {
        "episode": name,
        "stored_terminal_reward": int(episode["rewards"][-1]),
        "replay_final_success": success,
        "replay_first_success_step": first_success_step,
        "steps": step,
        "initial_observation_max_abs_difference": max(errors.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("can_low_dim_v15.hdf5"))
    parser.add_argument("--report", type=Path, default=Path("can_validation.json"))
    parser.add_argument("--all", action="store_true", help="Replay every verified pair.")
    parser.add_argument("--video-dir", type=Path, help="Record only the first pair.")
    args = parser.parse_args()
    with h5py.File(args.dataset, "r") as file:
        report = inspect_dataset(file)
        metadata = report["environment"]
        robosuite = load_robosuite()
        if robosuite.__version__ != metadata["env_version"]:
            raise RuntimeError(f"Dataset expects robosuite {metadata['env_version']}.")
        env = robosuite.make(metadata["env_name"], **metadata["env_kwargs"])
        results = []
        try:
            if env.action_spec[0].shape != tuple(report["action_shape"]):
                raise ValueError("Environment action shape differs from dataset.")
            if not all(np.allclose(bound, value) for bound, value in zip(env.action_spec, (-1, 1))):
                raise ValueError("Environment action bounds differ from dataset.")
            # Like robomimic, activate the joint-position observation when present.
            for key in env.observation_names:
                if "joint_pos" in key:
                    env.modify_observable(key, "active", True)
            for index, pair in enumerate(report["pairs"] if args.all else report["pairs"][:1]):
                for name in (pair["failure"], pair["success"]):
                    result = replay(env, name, file["data"][name], args.video_dir if index == 0 else None)
                    results.append(result)
                    if not args.all or index == 0:
                        print(result, flush=True)
                if args.all and (index + 1) % 20 == 0:
                    print(f"Replayed {index + 1} pairs", flush=True)
        finally:
            env.close()

    report["replays"] = results
    mismatches = [r["episode"] for r in results if r["stored_terminal_reward"] != r["replay_final_success"]]
    report["replay_mismatches"] = mismatches
    report["versions"] = {
        "python": sys.version.split()[0],
        **{name: importlib.metadata.version(name) for name in ("robosuite", "mujoco", "h5py")},
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(report['pairs'])} pairs; {len(results)} replays; {len(mismatches)} mismatches")
    if mismatches:
        raise SystemExit(f"Replay label mismatches: {', '.join(mismatches)}")


if __name__ == "__main__":
    main()
