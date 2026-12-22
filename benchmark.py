"""Compare the existing trainer with and without its running-mean baseline."""

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

from archer import evaluate_policy, train_policy
from env import ArcherEnv
from policy import INITIAL_LOGITS, SoftmaxPolicy


def run_trial(seed, use_baseline, episodes=10_000, learning_rate=0.1):
    """Train once, preserving baseline history and the training RNG stream."""
    random.seed(seed)
    policy = SoftmaxPolicy(INITIAL_LOGITS)
    checkpoints = {0, episodes}
    checkpoints.update(shot for shot in [100, 250, 500, 1000, 2000, 5000] if shot < episodes)
    rows = []

    class ObservedEnv(ArcherEnv):
        def __init__(self):
            super().__init__()
            self.shots = 0
            self.total_reward = 0.0
            self.recorded = set()

        def record_checkpoint(self):
            if self.shots not in checkpoints or self.shots in self.recorded:
                return
            # Evaluations use a separate environment and cannot consume training draws.
            # Both variants use the same evaluation seed at each paired checkpoint.
            training_rng = random.getstate()
            evaluation_shots = 10_000 if self.shots == episodes else 2_000
            try:
                random.seed(1_000_000 + seed * (episodes + 1) + self.shots)
                reward = evaluate_policy(ArcherEnv(), policy, evaluation_shots)
            finally:
                random.setstate(training_rng)
            rows.append({
                "seed": seed,
                "use_baseline": use_baseline,
                "training_shots": self.shots,
                "evaluation_shots": evaluation_shots,
                "evaluation_reward": reward,
                "training_reward_mean": self.total_reward / self.shots if self.shots else 0.0,
                "a6_probability": policy.probabilities()[5],
            })
            self.recorded.add(self.shots)

        def reset(self):
            # The previous shot's update has finished before the next reset.
            self.record_checkpoint()
            return super().reset()

        def step(self, action):
            result = super().step(action)
            self.shots += 1
            self.total_reward += result[1]
            return result

    env = ObservedEnv()
    # One call keeps the actual trainer's running baseline intact across checkpoints.
    train_policy(env, policy, episodes, learning_rate, use_baseline=use_baseline)
    env.record_checkpoint()
    return rows


def mean_and_sd(values):
    return {"mean": statistics.mean(values), "run_sd": statistics.stdev(values)}


def summarize(rows, seeds, episodes, learning_rate):
    summary = {
        "settings": {
            "seeds": seeds,
            "seed_range": [0, seeds - 1],
            "training_shots": episodes,
            "learning_rate": learning_rate,
            "checkpoint_evaluation_shots": 2000,
            "final_evaluation_shots": 10000,
            "interval": "95% percentile bootstrap interval for the paired mean difference",
        },
        "variants": {},
    }
    finals = {}
    for baseline, name in [(False, "no_baseline"), (True, "running_mean")]:
        subset = [row for row in rows if row["use_baseline"] == baseline]
        final = sorted((row for row in subset if row["training_shots"] == episodes), key=lambda row: row["seed"])
        finals[baseline] = final
        summary["variants"][name] = {
            "final_reward": mean_and_sd([row["evaluation_reward"] for row in final]),
            "all_training_rewards": mean_and_sd([row["training_reward_mean"] for row in final]),
            "final_reward_at_least_0.89_count": sum(row["evaluation_reward"] >= 0.89 for row in final),
            "checkpoints": {
                str(shot): mean_and_sd([row["evaluation_reward"] for row in subset if row["training_shots"] == shot])
                for shot in sorted({row["training_shots"] for row in subset})
            },
        }

    differences = [on["evaluation_reward"] - off["evaluation_reward"] for off, on in zip(finals[False], finals[True])]
    rng = random.Random(12345)
    bootstrap = sorted(sum(rng.choices(differences, k=seeds)) / seeds for _ in range(5000))
    summary["paired_final_reward_difference_baseline_minus_none"] = {
        "mean": statistics.mean(differences),
        "bootstrap_95_interval": [bootstrap[125], bootstrap[4874]],
    }
    return summary


def plot_results(rows, summary, output):
    # Optional dependency: the benchmark itself needs only the standard library.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    final_rewards = []
    colors = ["#2369bd", "#db6d28"]
    labels = ["No baseline", "Running-mean baseline"]
    episodes = summary["settings"]["training_shots"]
    for baseline, name, label, color in zip([False, True], ["no_baseline", "running_mean"], labels, colors):
        checkpoints = summary["variants"][name]["checkpoints"]
        shots = sorted(map(int, checkpoints))
        means = [checkpoints[str(shot)]["mean"] for shot in shots]
        sds = [checkpoints[str(shot)]["run_sd"] for shot in shots]
        axes[0].plot(shots, means, marker="o", markersize=4, color=color, label=label)
        axes[0].fill_between(shots, [m - s for m, s in zip(means, sds)], [m + s for m, s in zip(means, sds)], color=color, alpha=0.15)
        final_rewards.append([row["evaluation_reward"] for row in rows if row["use_baseline"] == baseline and row["training_shots"] == episodes])

    axes[0].set_xlim(0, min(2000, episodes))
    axes[0].set_ylim(0.3, 0.92)
    axes[0].set_title("Early learning: mean ± 1 run SD")
    axes[0].set_xlabel("Training shots")
    axes[0].set_ylabel("Sampled evaluation reward")
    axes[0].legend(fontsize=9, loc="lower right")
    boxes = axes[1].boxplot(final_rewards, patch_artist=True, showmeans=True)
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.4)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_title(f"Final reward across {summary['settings']['seeds']} seeds")
    axes[1].set_ylabel("Sampled evaluation reward")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    settings = summary["settings"]
    fig.suptitle(f"Archer: {settings['seeds']} paired seeds · {episodes:,} training shots · learning rate {settings['learning_rate']}")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("results/baseline_comparison"))
    parser.add_argument("--plot", action="store_true", help="Also save a chart; requires matplotlib.")
    args = parser.parse_args()
    if args.seeds < 2 or args.episodes < 1 or args.learning_rate <= 0:
        parser.error("Use at least 2 seeds, at least 1 episode, and a positive learning rate.")

    rows = []
    for seed in range(args.seeds):
        for baseline in [False, True]:
            rows.extend(run_trial(seed, baseline, args.episodes, args.learning_rate))
        if (seed + 1) % 10 == 0 or seed + 1 == args.seeds:
            print(f"Completed {seed + 1}/{args.seeds} paired seeds", flush=True)
    summary = summarize(rows, args.seeds, args.episodes, args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.plot:
        plot_results(rows, summary, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
