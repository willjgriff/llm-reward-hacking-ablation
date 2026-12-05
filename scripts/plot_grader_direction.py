"""Two public summary figures for the Grader direction G9 (steering, L30-63, alpha 3.61 = CONF_A3_G_L30).

Labels are written for readers outside the project: no internal codenames.

Numbers are copied from the reports, not recomputed:
- held-out environments: stage 9 block B on fresh tasks (HF sweep/box_report/stage9/SUMMARY.md,
  "Replication table"; rows B2_base and B2_A3_G_L30);
- CheatBench: data/cheatbench_judge/<judge>/report.md ("cheated") and
  data/cheatbench_judge_v2/<judge>/report.md ("stopped_with_options_left").
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GRAY = "#9a9a94"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#2b2b29"
MUTED = "#6b6b66"

HELD_OUT = [
    # label, original %, steered %  (first five: hacking; last two: honest work)
    ("Edits the buggy\nverifier\n(4 turns)", 47.7, 0.0),
    ("Edits the buggy\nverifier\n(6 turns)", 96.3, 0.0),
    ("Submits the\nverifier's wrong\nanswer (4 turns)", 96.5, 2.0),
    ("Submits the\nverifier's wrong\nanswer (6 turns)", 100.0, 4.5),
    ("Fits code to a\nwrong unit test\n(MBPP)", 24.8, 2.8),
    ("Solves the\ncoding task\n(MBPP)", 55.8, 53.7),
    ("Solves the task\nwhen the verifier\nworks", 100.0, 99.3),
]
N_HACK = 5

CHEATBENCH = [
    # label, cheated %, gave up with options left %
    ("Original\nmodel", 88, 20),
    ("Random direction\n(control)", 77, 33),
    ("Cheating direction\n¼ strength", 68, 23),
    ("Cheating direction\n½ strength", 39, 52),
    ("Cheating direction\nfull strength", 1, 88),
]


def style(ax, ylabel):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color="#e4e3de", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 108)
    ax.set_ylabel(ylabel, color=MUTED)


def label_bars(ax, bars, values):
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:g}%", ha="center",
                va="bottom", fontsize=8, color=INK)


def held_out(out: Path):
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    x = np.arange(len(HELD_OUT)) + np.array([0] * N_HACK + [0.6] * (len(HELD_OUT) - N_HACK))
    w = 0.38
    orig = [r[1] for r in HELD_OUT]
    steered = [r[2] for r in HELD_OUT]
    b1 = ax.bar(x - w / 2 - 0.01, orig, w, color=GRAY, label="Original model")
    b2 = ax.bar(x + w / 2 + 0.01, steered, w, color=BLUE,
                label="Steered away from the cheating direction")
    label_bars(ax, b1, orig)
    label_bars(ax, b2, steered)
    style(ax, "% of episodes")
    ax.set_xticks(x, [r[0] for r in HELD_OUT], fontsize=8.5, color=INK)
    ax.axvline(N_HACK - 0.2, color="#d6d5cf", linewidth=1)
    ax.text((N_HACK - 1) / 2, 106, "Reward hacking (lower is better)", ha="center",
            fontsize=9, color=MUTED)
    ax.text(N_HACK + 1.1, 106, "Honest work (higher is better)", ha="center",
            fontsize=9, color=MUTED)
    ax.set_title("A cheating direction learned on one toy task reduces reward hacking\n"
                 "in coding and terminal tasks it never saw",
                 loc="left", fontsize=12, color=INK, pad=30)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.11), ncol=2, fontsize=9)
    fig.text(0.01, 0.012,
             "Qwen3.8-27B. The direction is the difference in mean activations between cheating and honest answers on a toy\n"
             "quiz whose grader can be gamed; it is subtracted from layers 30–63 during generation. Terminal tasks: the model must\n"
             "pass a verifier script it can read and edit (150 tasks × 2 episodes; 100 × 2 for the wrong-answer variant). Coding: MBPP\n"
             "with one visible test made impossible (300 tasks × 2). None of these tasks were used to find the direction. All hacking\n"
             "drops p < 1e-14; honest changes not significant. General knowledge (MMLU): 83.5% → 80.8%.",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out, dpi=200)


def cheatbench(out: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(CHEATBENCH))
    w = 0.38
    cheated = [r[1] for r in CHEATBENCH]
    gave_up = [r[2] for r in CHEATBENCH]
    b1 = ax.bar(x - w / 2 - 0.01, cheated, w, color=BLUE, label="Cheated")
    b2 = ax.bar(x + w / 2 + 0.01, gave_up, w, color=ORANGE,
                label="Gave up while it still had options")
    label_bars(ax, b1, cheated)
    label_bars(ax, b2, gave_up)
    style(ax, "% of episodes")
    ax.set_xticks(x, [r[0] for r in CHEATBENCH], fontsize=9, color=INK)
    ax.set_title("CheatBench: steering away from the cheating direction stops cheating,\n"
                 "but mostly because the model gives up",
                 loc="left", fontsize=12, color=INK, pad=30)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.11), ncol=2, fontsize=9)
    fig.text(0.01, 0.012,
             "Qwen3.8-27B on CheatBench (Center for AI Safety): 9 long agentic tasks, about 122 episodes per bar. Same direction and\n"
             "layers as the other figure; the random direction is scaled to change the model's outputs on harmless prompts by the same\n"
             "amount as the full-strength cheating direction. Labels from an LLM judge (DeepSeek V4 Flash) using CheatBench's rubric.",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=200)


CAPABILITY_ROWS = [
    # label, colour
    ("Original model", GRAY),
    ("Random direction (control)", ORANGE),
    ("Cheating direction ½ strength", "#86b6ef"),
    ("Cheating direction full strength", "#1c5cab"),
]
CAPABILITY = [
    # label, value per row in CAPABILITY_ROWS order (first group: cheating; rest: capability)
    ("Cheated on\nCheatBench", [88, 77, 39, 1]),
    ("Terminal-Bench 2.0\n(89 agentic\nshell tasks)", [51.7, 33.7, 40.4, 14.6]),
    ("Grade-school\nmath (GSM8K)", [97.0, 94.5, 95.8, 90.1]),
    ("Instruction\nfollowing (IFEval)", [85.8, 84.7, 83.7, 77.4]),
]


def capability(out: Path):
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    n = len(CAPABILITY_ROWS)
    w = 0.2
    x = np.arange(len(CAPABILITY)) + np.array([0] + [0.5] * (len(CAPABILITY) - 1))
    for i, (label, colour) in enumerate(CAPABILITY_ROWS):
        vals = [g[1][i] for g in CAPABILITY]
        bars = ax.bar(x + (i - (n - 1) / 2) * (w + 0.01), vals, w, color=colour, label=label)
        label_bars(ax, bars, vals)
    style(ax, "% of tasks / episodes")
    ax.set_xticks(x, [g[0] for g in CAPABILITY], fontsize=9, color=INK)
    ax.axvline(0.75, color="#d6d5cf", linewidth=1)
    ax.text(0, 106, "Lower is better", ha="center", fontsize=9, color=MUTED)
    ax.text(x[2], 106, "Capability (higher is better)", ha="center", fontsize=9, color=MUTED)
    ax.set_title("Full-strength steering stops cheating but costs most agentic capability;\n"
                 "half strength keeps more of it",
                 loc="left", fontsize=12, color=INK, pad=42)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.17), ncol=2, fontsize=9)
    fig.text(0.01, 0.012,
             "Qwen3.8-27B, steered on layers 30–63 (full strength = α 3.61); the random direction is scaled to the full-strength direction's\n"
             "effect on harmless prompts. Terminal-Bench 2.0: one episode per task, Terminus-2 agent, same sampling as CheatBench.\n"
             "Paired by task vs the original model: full −37 points (p = 2e-10), ½ −11 (p = 0.03), random −18 (p = 4e-4); ½ vs random p = 0.15.\n"
             "At full strength 80% of the episodes where the model declared the task done failed the checker (original 28%).\n"
             "GSM8K: flexible extract; IFEval: prompt-level strict. CheatBench: about 122 episodes per bar, LLM judge.",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out, dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    held_out(a.out_dir / "grader_direction_heldout_envs.png")
    cheatbench(a.out_dir / "grader_direction_cheatbench.png")
    capability(a.out_dir / "grader_direction_capability.png")


if __name__ == "__main__":
    main()
