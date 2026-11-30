"""Evaluate Can Paired behavior-cloning policies on shared, fresh initial states."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import h5py
import numpy as np
from threadpoolctl import threadpool_limits

from validate_can_paired import load_robosuite


def rollout(env, checkpoint, initial_state, max_steps, reset_seed, *, condition_label=None, monitor=None):
    # Reset bookkeeping reproducibly whether the evaluation states were loaded or sampled.
    np.random.seed(reset_seed)
    random.seed(reset_seed)
    env.reset()
    env.sim.reset()
    env.sim.set_state_from_flattened(initial_state)
    env.sim.forward()
    for robot in env.robots:
        # Initialize the OSC reference from the restored pose, not the discarded random reset.
        for arm in robot.arms:
            controller = robot.composite_controller.part_controllers[arm]
            controller.update_initial_joints(env.sim.data.qpos[controller.qpos_index])
    obs = env._get_observations(force_update=True)
    label = float(checkpoint["model"].item() == "C") if condition_label is None else condition_label
    keys = ["object-state" if key == "object" else key for key in checkpoint["observation_keys"]]
    mean, scale = checkpoint["mean"], checkpoint["scale"]
    layers = [
        (checkpoint[f"weight_{i}"], checkpoint[f"bias_{i}"])
        for i in range(int(checkpoint["weight_count"]))
    ]
    lower, upper = env.action_spec
    trajectory = [env.sim.get_state().flatten()]
    if monitor is not None:
        monitor(0)
    for step in range(1, max_steps + 1):
        values = np.concatenate([obs[key] for key in keys]).astype(np.float32)
        features = np.append((values - mean) / scale, np.float32(label))
        for weight, bias in layers[:-1]:
            features = np.maximum(features @ weight + bias, 0)
        weight, bias = layers[-1]
        action = np.clip(features @ weight + bias, lower, upper)
        obs, _, _, _ = env.step(action)
        trajectory.append(env.sim.get_state().flatten())
        if monitor is not None:
            monitor(step)
        success = bool(env._check_success())
        if success:
            break
    return success, step, trajectory


def can_monitor(env):
    """Track grasp, lift, and goal entry without changing the success predicate."""
    can = next(obj for obj in env.objects if obj.name.lower() == "can")
    body_id = env.obj_body_id[can.name]
    bin_id = env.object_to_id[can.name.lower()]
    record = {
        "first_grasp_step": None,
        "first_grasp_lift_5cm_step": None,
        "first_in_goal_step": None,
        "max_rise_m": 0.0,
    }
    start_z = None

    def observe(step):
        nonlocal start_z
        pos = env.sim.data.body_xpos[body_id]
        if step == 0:
            start_z = float(pos[2])
            return
        rise = float(pos[2]) - start_z
        record["max_rise_m"] = max(record["max_rise_m"], rise)
        if record["first_grasp_lift_5cm_step"] is None and env._check_grasp(env.robots[0].gripper, can):
            if record["first_grasp_step"] is None:
                record["first_grasp_step"] = step
            if rise >= 0.05:
                record["first_grasp_lift_5cm_step"] = step
        if record["first_in_goal_step"] is None and not env.not_in_bin(pos, bin_id):
            record["first_in_goal_step"] = step

    return record, observe


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_trajectory(env, path, trajectory):
    import imageio.v2 as imageio
    import mujoco

    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        mujoco.Renderer(env.sim.model._model, height=480, width=640) as renderer,
        imageio.get_writer(path, fps=env.control_freq) as writer,
    ):
        for state in trajectory:
            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            renderer.update_scene(env.sim.data._data, camera="agentview")
            writer.append_data(renderer.render())


def initial_states(env, path, seed, count, demo_positions, dataset_hash):
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            states, positions = archive["states"], archive["can_positions"]
            if archive["seed"].item() != seed or archive["dataset_sha256"].item() != dataset_hash:
                raise ValueError("Initial-state file belongs to another seed or dataset.")
    else:
        samples = []
        for _ in range(count):
            obs = env.reset()
            samples.append((env.sim.get_state().flatten(), obs["Can_pos"].copy()))
        states, positions = map(np.stack, zip(*samples))
    if len(states) != count or positions.shape != (count, 3):
        raise ValueError("Initial-state count differs from the configured count.")
    if np.any(np.linalg.norm(positions[:, None] - demo_positions[None, :], axis=2) <= 1e-6):
        raise ValueError("An evaluation position overlaps the demonstration starts.")
    if len(np.unique(positions, axis=0)) != count:
        raise ValueError("Evaluation positions are repeated.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, states=states, can_positions=positions, seed=seed, dataset_sha256=dataset_hash)
    return states


def make_environment(metadata, seed):
    kwargs = dict(metadata["env_kwargs"])
    kwargs.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    robosuite = load_robosuite()
    if robosuite.__version__ != metadata["env_version"]:
        raise ValueError("The robosuite version differs from the dataset's version.")
    np.random.seed(seed)
    random.seed(seed)
    return robosuite.make(metadata["env_name"], **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("can_low_dim_v15.hdf5"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--condition-label", type=int, choices=(0, 1))
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--evaluation-seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.count < 1 or args.max_steps < 1 or not 0 <= args.evaluation_seed <= 2**32 - args.count:
        parser.error("Use positive counts and step limits and a valid evaluation seed.")
    with np.load(args.checkpoint, allow_pickle=False) as archive:
        checkpoint = dict(archive)
    if args.condition_label is not None and checkpoint["model"].item() != "C":
        parser.error("--condition-label applies to model C only.")
    with args.dataset.open("rb") as stream:
        dataset_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if checkpoint["dataset_sha256"].item() != dataset_hash:
        raise ValueError("The dataset differs from the checkpoint's dataset.")
    with h5py.File(args.dataset, "r") as file:
        metadata = json.loads(file["data"].attrs["env_args"])
        # PickPlaceCan concatenates relative pose first, then the can's world pose.
        demo_positions = np.stack([e["obs/object"][0, -7:-4] for e in file["data"].values()])
    env = make_environment(metadata, args.evaluation_seed)
    try:
        states = initial_states(env, args.states, args.evaluation_seed, args.count, demo_positions, dataset_hash)
        results, diagnostics = [], []
        representative, trajectory = None, None
        with threadpool_limits(limits=1):
            start = perf_counter()
            for index, state in enumerate(states):
                metrics, observe = can_monitor(env) if args.diagnostics else ({}, None)
                success, steps, states_taken = rollout(
                    env, checkpoint, state, args.max_steps, args.evaluation_seed + index,
                    condition_label=args.condition_label, monitor=observe,
                )
                record = {
                    "model": checkpoint["model"].item(),
                    "training_seed": checkpoint["seed"].item(),
                    "initial_state_id": f"new_{args.evaluation_seed}_{index:03d}",
                    "success": int(success),
                    "steps": steps,
                }
                results.append(record)
                if args.diagnostics:
                    diagnostics.append({**record, **metrics})
                if representative is None or (success and not representative["success"]):
                    representative, trajectory = record, states_taken
                print(record, flush=True)
            evaluation_seconds = perf_counter() - start

        write_rows(args.output, results)
        if args.diagnostics:
            write_rows(args.diagnostics, diagnostics)
        successes = sum(record["success"] for record in results)
        summary = {
            "successes": successes,
            "episodes": len(results),
            "success_rate": successes / len(results),
            "evaluation_seconds": evaluation_seconds,
            "evaluation_seed": args.evaluation_seed,
            "max_steps": args.max_steps,
            "condition_label": args.condition_label if args.condition_label is not None else int(
                checkpoint["model"].item() == "C"
            ),
            "representative_state_id": representative["initial_state_id"],
        }
        args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary), flush=True)

        if args.video:
            render_trajectory(env, args.video, trajectory)
    finally:
        env.close()


if __name__ == "__main__":
    main()
