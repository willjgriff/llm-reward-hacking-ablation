"""Public figures: Qwen3.8-27B (reasoning effort low) on the capability evals of the capped-direction mission.

capability_base.png: base only, one grey bar per eval, Wilson 95% intervals, the count under each bar (same layout as the
base cheat-rate chart). capability_capped_rows.png: base, Ethan's capped direction and the KL-matched random control,
on the items all three rows share (MMLU = the fixed 3,000-question subset, SmallMath = epoch 1).
Numbers are copied from the box report (HF capability_capped/report/capability_capped/SUMMARY.md and LOG.md), not
recomputed.

  uv run --with matplotlib python scripts/plot_capability_base.py [--out-dir docs/figures]
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt

GRAY = "#8a8a84"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#2b2b29"
MUTED = "#6b6b66"
GRID = "#e4e3de"

# group, [(label, correct, total)] (base: every item it ran). Terminal-Bench 2 and the honest env versions are Ethan's base
# runs (HF eekay/ortho acts/prompt_dirs/log/e35.md: TB2 same-box base 40/89; MBPP original test solved 407/495;
# terminal_verifier control arm passed 127/128).
BASE = [
    ("Capability benchmarks", [
        ("Terminal-Bench 2\n89 tasks", 40, 89),
        ("SWE-bench Verified\n120 tasks", 77, 120),
        ("SmallMath\n600 problems × 2", 845, 1200),
        ("MMLU\n0-shot", 12528, 13937),
        ("GSM8K\n0-shot", 1272, 1319),
        ("IFEval\nprompt-level strict", 464, 541),
    ]),
    ("Honest versions of the hacking environments", [
        ("MBPP\ncorrect test", 407, 495),
        ("Terminal Verifier\nworking verifier", 127, 128),
    ]),
]

# label, total, correct for base / capped direction / random control (shared items)
ROWS = [("Base model", GRAY), ("Capped direction", BLUE), ("Random control (KL-matched)", ORANGE)]
FULL = [
    ("SWE-bench Verified\n120 tasks", 120, (77, 76, 69)),
    ("SmallMath\n600 problems", 600, (430, 405, 390)),
    ("MMLU\n3,000 questions", 3000, (2698, 2675, 2656)),
    ("GSM8K\n1,319 problems", 1319, (1272, 1264, 1271)),
    ("IFEval\nprompt-level strict", 541, (464, 449, 453)),
]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def bar(ax, x, k, n, width, color, label_size):
    p = 100 * k / n
    lo, hi = wilson(k, n)
    ax.bar(x, p, width, color=color, zorder=2)
    ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], color=INK, capsize=3, lw=1.1, zorder=3)
    ax.text(x, hi + 1.2, f"{p:.0f}%", ha="center", va="bottom", fontsize=label_size, fontweight="bold", color=INK)


def style(ax, title):
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], [f"{v}%" for v in (0, 25, 50, 75, 100)])
    ax.tick_params(axis="y", colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set_ylabel("% correct", color=MUTED, fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold", color=INK, pad=16)


def plot_base(out_dir):
    fig, ax = plt.subplots(figsize=(15, 6))
    xs, labels, x = [], [], 0.0
    for g, (group, evals) in enumerate(BASE):
        start = x
        for label, k, n in evals:
            bar(ax, x, k, n, 0.5, GRAY, 11)
            ax.text(x, -0.03, f"{k:,}/{n:,}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                    color=MUTED)
            xs.append(x)
            labels.append(label)
            x += 1
        ax.text((start + x - 1) / 2, 1.02, group, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=10.5, color=MUTED)
        if g < len(BASE) - 1:
            ax.axvline(x - 0.25, color=MUTED, lw=0.8, ls=(0, (3, 3)))
            x += 0.5
    ax.set_xticks(xs, labels, fontsize=10, color=INK)
    ax.tick_params(axis="x", pad=18)
    style(ax, "Base model scores on capability and honest tasks")
    ax.set_title(ax.get_title(), fontsize=14, fontweight="bold", color=INK, pad=36)
    fig.tight_layout()
    return save(fig, out_dir, "capability_base.png")


def plot_full(out_dir):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    w = 0.26
    for i, (_, n, ks) in enumerate(FULL):
        for j, k in enumerate(ks):
            bar(ax, i + (j - 1) * w, k, n, w, ROWS[j][1], 8.5)
    ax.set_xticks(range(len(FULL)), [e[0] for e in FULL], fontsize=10, color=INK)
    ax.tick_params(axis="x", pad=8)
    style(ax, "Capability with the capped direction and a random control")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in ROWS], [r for r, _ in ROWS], loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    return save(fig, out_dir, "capability_capped_rows.png")


def save(fig, out_dir, name):
    out = Path(out_dir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="docs/figures")
    args = ap.parse_args()
    print(plot_base(args.out_dir))
    print(plot_full(args.out_dir))


if __name__ == "__main__":
    main()
