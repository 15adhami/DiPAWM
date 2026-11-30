"""Explicit Stage 1 plotting: each metric is loaded into its own named arrays,
then plotted separately, so you can edit/preprocess any array in between.

Usage:
    python scripts/stage1_plot_explicit.py runs/<stage1_run>/seed0 --out stage1_metrics.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_stage1_tensorboard import load_scalar

parser = argparse.ArgumentParser()
parser.add_argument("run_dir", type=Path)
parser.add_argument("--out", type=Path, default=Path("stage1_metrics.png"))
args = parser.parse_args()
run_dir: Path = args.run_dir

# ---------------------------------------------------------------- load
episode_return_steps, episode_return = load_scalar(run_dir, "train/episode_return")
mean_return_100_steps, mean_return_100 = load_scalar(run_dir, "train/mean_episode_return_100")
cont_acc_steps, cont_acc = load_scalar(run_dir, "wm_eval/continuation_accuracy")
reward_mae_steps, reward_mae = load_scalar(run_dir, "wm_eval/reward_mae_mean")
state_mse_first_steps, state_mse_first = load_scalar(run_dir, "wm_eval/state_mse_first_step")
state_mse_last_steps, state_mse_last = load_scalar(run_dir, "wm_eval/state_mse_last_step")
real_return_k_steps, real_return_k = load_scalar(run_dir, "wm_eval/real_return_k_step")

# ---------------------------------------------------------- preprocess
# Edit the arrays here, e.g.:
#   window = 20
#   episode_return = np.convolve(episode_return, np.ones(window) / window, mode="valid")
#   episode_return_steps = episode_return_steps[window - 1:]
#   state_mse_first = np.log10(state_mse_first)

# ---------------------------------------------------------------- plot
fig, axes = plt.subplots(2, 3, figsize=(16, 9))


def draw(ax, steps: np.ndarray, values: np.ndarray, title: str) -> None:
    ax.set_title(title)
    ax.set_xlabel("env steps")
    ax.grid(alpha=0.3)
    if len(steps) == 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color="gray")
        return
    ax.plot(steps, values, linewidth=1.2)


draw(axes[0, 0], episode_return_steps, episode_return, "Episode Return")
draw(axes[0, 1], cont_acc_steps, cont_acc, "Continuation Accuracy")
draw(axes[0, 2], reward_mae_steps, reward_mae, "Reward Mean Absolute Error")
draw(axes[1, 0], state_mse_first_steps, state_mse_first, "1-Step State MSE")
draw(axes[1, 1], state_mse_last_steps, state_mse_last, "Last-Step State MSE")
draw(axes[1, 2], real_return_k_steps, real_return_k, "Real Return (k-step)")

fig.suptitle(f"Stage 1 metrics — {run_dir}", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(args.out, dpi=150)
print(f"saved {args.out}")
