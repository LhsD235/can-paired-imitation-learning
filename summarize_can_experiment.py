"""Validate and aggregate the held-out Can experiment, then plot its results."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from compare_can_bc import read_rollouts
from evaluate_can_bc import write_rows


def load_run(directory, protocol, model, seed, state_ids, *, label_zero=False):
    name = f"{model}_seed{seed}"
    training = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    if label_zero:
        directory = directory / "c_label0"
    prefix = directory / name
    evaluation = json.loads((directory / f"{name}_rollouts.json").read_text(encoding="utf-8"))
    if (training["model"], training["seed"], training["updates"], training["device"]) != (
        model, seed, protocol["updates"], "CPU"
    ):
        raise ValueError(f"Training settings differ from the protocol in {prefix}.")
    if (evaluation["evaluation_seed"], evaluation["max_steps"], evaluation["condition_label"]) != (
        protocol["evaluation_seed"], protocol["max_steps"], int(model == "C" and not label_zero)
    ):
        raise ValueError(f"Evaluation settings differ from the protocol in {prefix}.")
    results = read_rollouts(directory / f"{prefix.name}_rollouts.csv", model, seed)
    if results.keys() != set(state_ids):
        raise ValueError(f"Evaluation states differ from the fixed bank in {prefix}.")
    if any(steps > protocol["max_steps"] or (not success and steps != protocol["max_steps"])
           for success, steps in results.values()):
        raise ValueError(f"Invalid rollout termination in {prefix}.")
    with (directory / f"{prefix.name}_diagnostics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    diagnostics = {row["initial_state_id"]: row for row in rows}
    if len(rows) != len(results) or diagnostics.keys() != results.keys():
        raise ValueError(f"Diagnostic states differ from the rollout states in {prefix}.")
    for state_id, (success, steps) in results.items():
        row = diagnostics[state_id]
        if (row["model"], int(row["training_seed"]), int(row["success"]), int(row["steps"])) != (
            model, seed, success, steps
        ):
            raise ValueError(f"Diagnostic and rollout outcomes differ at {prefix}/{state_id}.")
        grasp, lift, goal = (int(row[key]) if row[key] else None for key in (
            "first_grasp_step", "first_grasp_lift_5cm_step", "first_in_goal_step"
        ))
        if any(step is not None and not (1 <= step <= steps) for step in (grasp, lift, goal)):
            raise ValueError(f"Invalid diagnostic step at {prefix}/{state_id}.")
        if (lift is not None and (grasp is None or lift < grasp)) or (success and goal is None):
            raise ValueError(f"Inconsistent diagnostic milestones at {prefix}/{state_id}.")
    return results, diagnostics, training, evaluation


def failure_stage(row):
    if row["first_in_goal_step"]:
        return "entered_goal_without_success"
    if row["first_grasp_lift_5cm_step"]:
        return "lifted_without_goal_entry"
    if row["first_grasp_step"]:
        return "grasped_without_5cm_lift"
    return "no_two_finger_contact"


def plot_results(directory, per_seed, totals):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, delta_ax) = plt.subplots(
        1, 2, figsize=(10.8, 4.4), width_ratios=(1, 1.4), layout="constrained"
    )
    colors = ["#546D8A", "#B35B3D", "#157A71"]
    models = list("ABC")
    values = [totals[model]["success_rate_percent"] for model in models]
    ax.bar(models, values, color=colors, alpha=0.9, width=0.57)
    for x, model in enumerate(models):
        seed_values = [row[f"{model}_success_percent"] for row in per_seed]
        ax.scatter(x + np.linspace(-0.12, 0.12, len(per_seed)), seed_values,
                   color="#172838", edgecolors="white", zorder=3)
        ax.text(x, max(seed_values) + 3.5, f"{values[x]:.1f}%", ha="center", va="bottom")
    ax.set(ylim=(0, 109), yticks=range(0, 101, 20), ylabel="Task success (%)", title="Success by model")
    ax.set_xlabel("Each dot represents one training seed")

    seeds = [str(row["training_seed"]) for row in per_seed]
    differences = [row["C_minus_B_pp"] for row in per_seed]
    bars = delta_ax.bar(seeds, differences, color=[colors[2] if d >= 0 else colors[1] for d in differences])
    delta_ax.bar_label(bars, fmt="%+.0f", padding=4,
                       bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.45})
    delta_ax.axhline(0, color="#56606b", linewidth=0.9)
    delta_ax.axhline(np.mean(differences), color="#172838", linestyle="--", linewidth=1.2,
                     label=f"Mean {np.mean(differences):+.1f} pp")
    delta_ax.set(ylim=(min(-7, min(differences) - 7), max(8, max(differences) + 9)),
                 xlabel="Training seed", ylabel="C − B (percentage points)", title="Paired difference")
    delta_ax.legend(loc="best", frameon=False)
    for axis in (ax, delta_ax):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
        axis.set_axisbelow(True)
    fig.suptitle("Can Paired | 5 training seeds × 50 shared held-out starts", fontweight="bold")
    fig.savefig(directory / "success_rates.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("can_main"))
    parser.add_argument("--include-label-zero", action="store_true")
    args = parser.parse_args()
    directory = args.directory
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    count = protocol["evaluation_states"]
    state_ids = [f"new_{protocol['evaluation_seed']}_{i:03d}" for i in range(count)]
    per_seed, paired, rollouts, stage_rows = [], [], [], []
    failures = {model: Counter() for model in protocol["models"]}
    milestones = {model: Counter() for model in protocol["models"]}
    timings, label_probe_rows = {}, []
    label_zero_milestones = Counter()
    discordant_failures = {model: Counter() for model in "BC"}

    for seed in protocol["training_seeds"]:
        runs = {}
        stages_for_seed = {}
        for model in protocol["models"]:
            results, diagnostics, training, evaluation = load_run(directory, protocol, model, seed, state_ids)
            runs[model] = results
            timings[f"{model}_seed{seed}"] = {
                "training_seconds": training["training_seconds"],
                "evaluation_seconds": evaluation["evaluation_seconds"],
                "validation_action_mse": training["validation_action_mse"],
            }
            for state_id in state_ids:
                success, steps = results[state_id]
                rollouts.append(dict(model=model, training_seed=seed, initial_state_id=state_id,
                                     success=success, steps=steps))
                row = diagnostics[state_id]
                stage = "success" if success else failure_stage(row)
                stages_for_seed[model, state_id] = stage
                stage_rows.append({**row, "failure_stage": stage})
                if not success:
                    failures[model][stage] += 1
                for key in ("first_grasp_step", "first_grasp_lift_5cm_step", "first_in_goal_step"):
                    milestones[model][key] += bool(row[key])
        if args.include_label_zero:
            label_zero, label_zero_diagnostics, _, _ = load_run(directory, protocol, "C", seed, state_ids, label_zero=True)
            for state_id in state_ids:
                c0, steps0 = label_zero[state_id]
                c1, steps1 = runs["C"][state_id]
                label_probe_rows.append(dict(training_seed=seed, initial_state_id=state_id,
                                             C0_success=c0, C1_success=c1, C0_steps=steps0, C1_steps=steps1))
                for key in ("first_grasp_step", "first_grasp_lift_5cm_step", "first_in_goal_step"):
                    label_zero_milestones[key] += bool(label_zero_diagnostics[state_id][key])
        outcomes = Counter()
        for state_id in state_ids:
            (b, b_steps), (c, c_steps) = (runs[model][state_id] for model in "BC")
            outcomes[b, c] += 1
            if b != c:
                failed_model = "C" if b else "B"
                discordant_failures[failed_model][stages_for_seed[failed_model, state_id]] += 1
            paired.append(dict(training_seed=seed, initial_state_id=state_id, B_success=b, C_success=c,
                               B_steps=b_steps, C_steps=c_steps, C_minus_B=c - b))
        successes = {model: sum(v[0] for v in results.values()) for model, results in runs.items()}
        per_seed.append({
            "training_seed": seed, **{f"{m}_successes": n for m, n in successes.items()},
            **{f"{m}_success_percent": 100 * n / count for m, n in successes.items()},
            "C_minus_B_pp": 100 * (successes["C"] - successes["B"]) / count,
            "C_only": outcomes[0, 1], "B_only": outcomes[1, 0],
            "both_success": outcomes[1, 1], "both_failure": outcomes[0, 0],
        })
    attempts = count * len(per_seed)
    totals = {}
    for model in protocol["models"]:
        successes = sum(row[f"{model}_successes"] for row in per_seed)
        success_steps = [row["steps"] for row in rollouts if row["model"] == model and row["success"]]
        totals[model] = dict(successes=successes, episodes=attempts, success_rate_percent=100 * successes / attempts,
                             median_steps_when_successful=float(np.median(success_steps)) if success_steps else None,
                             milestones=dict(milestones[model]), failed_episode_stages=dict(failures[model]))

    all_deltas = np.array([row["C_minus_B"] for row in paired]).reshape(len(per_seed), count)
    state_deltas = all_deltas.sum(axis=0)
    summary = {
        "protocol": protocol, "models": totals, "per_seed": per_seed,
        "C_minus_B_pp": 100 * int(all_deltas.sum()) / attempts,
        "C_minus_A_pp": 100 * (totals["C"]["successes"] - totals["A"]["successes"]) / attempts,
        "paired_counts": {key: sum(row[key] for row in per_seed) for key in
                          ("C_only", "B_only", "both_success", "both_failure")},
        "paired_failures_by_stage": {model: dict(counts) for model, counts in discordant_failures.items()},
        "starts_by_net_difference_across_seeds": {
            "C_more": int((state_deltas > 0).sum()), "tie": int((state_deltas == 0).sum()),
            "B_more": int((state_deltas < 0).sum()),
        },
        "timings": timings,
    }
    for label, rows in (("rollouts", rollouts), ("BC_paired", paired), ("by_seed", per_seed),
                        ("rollout_diagnostics", stage_rows)):
        write_rows(directory / f"{label}.csv", rows)
    if args.include_label_zero:
        outcomes = Counter((row["C0_success"], row["C1_success"]) for row in label_probe_rows)
        summary["C_label_probe"] = {
            "episodes_per_label": attempts,
            "label_0_successes": outcomes[1, 0] + outcomes[1, 1],
            "label_1_successes": outcomes[0, 1] + outcomes[1, 1],
            "label_1_only": outcomes[0, 1],
            "label_0_only": outcomes[1, 0],
            "both_success": outcomes[1, 1],
            "both_failure": outcomes[0, 0],
            "label_0_milestones": dict(label_zero_milestones),
            "label_0_successes_by_seed": {
                seed: sum(row["C0_success"] for row in label_probe_rows if row["training_seed"] == seed)
                for seed in protocol["training_seeds"]
            },
        }
        write_rows(directory / "C_label_probe.csv", label_probe_rows)
    report = json.dumps(summary, indent=2)
    (directory / "summary.json").write_text(report + "\n", encoding="utf-8")
    plot_results(directory, per_seed, totals)
    print(report)


if __name__ == "__main__":
    main()
