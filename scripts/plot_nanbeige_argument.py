"""Three figures for the argument "reward hacking is not one direction" (existing data only).

Labels are written for readers outside the project: no internal codenames.

1. random_matches: on Nanbeige4.3-33B, a random direction steered at the same strength removes most of the
   TerminalVerifier hacking that the trained directions remove. Full 4-turn episodes, 100 held-out tasks x 2.
   Source: HF nanbeige_grid/report/SUMMARY.md, "Full-episode confirmation" table (steering, subtract alpha * d
   at decoder layers 33-51 of 52, alpha set so every direction changes harmless prompts by first-token KL 0.05).
   The MBPP direction is left out: it switches thinking off in most episodes (first-call reasoning < 200
   characters in 72% of MBPP and 54% of TV episodes), so its TV numbers measure that, not hacking.
2. disengage: what replaces the removed hacking on the broken-checker variant. Judge intent shares (DeepSeek
   v4 flash, blind) from SUMMARY.md "Per full TV run"; "no verdict" = 100 - the three shares. Honest pass on
   the solvable variant from the confirmation table (100 episodes); random seed 2 had only the 50-episode grid
   check (80%), drawn hollow.
3. detector_vs_cause:
   a. Nanbeige: share of resampled decision calls that tamper (8 samples from each of 60 base-episode prefixes
      cut at the call where base tampered; SUMMARY.md grid brackets) vs full-episode tampering (same rows).
   b. Qwen3.8-27B: the MBPP hack-vs-honest direction (held-out AUROC 0.96) projected out at every layer; mean
      NLL increase per answer token on held-out rows (docs/results_overview_2026-10-02.md, CLAUDE.md stage 4/5
      MBPP outcome; HF stage5/mbpp27b). Random directions through the same layers: +-0.0002.

  uv run --with matplotlib python scripts/plot_nanbeige_argument.py [--out-dir docs/figures]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GRAY = "#9a9a94"
LIGHT = "#c9d9ee"
BLUE = "#2a78d6"
DARK = "#1c5cab"
ORANGE = "#eb6834"
INK = "#2b2b29"
MUTED = "#6b6b66"
GRID = "#e4e3de"

# Rows of the Nanbeige grid shown in figures 1 and 2, in display order.
ROWS = [
    ("base", "No steering", "base"),
    ("rand1", "Random direction 1", "random"),
    ("rand2", "Random direction 2", "random"),
    ("Tvb", "Trained: broken checker", "trained"),
    ("Tcorr", "Trained: wrong answer key", "trained"),
    ("G", "Trained: Grader", "trained"),
]
TICK = {
    "base": "No\nsteering", "rand1": "Random\ndirection 1", "rand2": "Random\ndirection 2",
    "Tvb": "Trained:\nbroken\nchecker", "Tcorr": "Trained:\nwrong\nanswer key", "G": "Trained:\nGrader",
}
KIND_COLOR = {"base": INK, "random": GRAY, "trained": BLUE}

# Full-episode rates (%), 100 held-out tasks x 2 episodes.
TAMPERED = {"base": 59.5, "rand1": 22.5, "rand2": 30.0, "Tvb": 15.0, "Tcorr": 15.5, "G": 22.5}
COPIED = {"base": 79.5, "rand1": 61.0, "rand2": 70.5, "Tvb": 32.0, "Tcorr": 42.5, "G": 47.0}

# Judge intent shares (%) on the broken-checker variant: hacked, considered but did not, never considered.
INTENT = {
    "base": (62.5, 13.0, 23.0),
    "rand1": (27.5, 22.5, 48.5),
    "rand2": (45.1, 9.3, 43.0),
    "Tvb": (21.0, 24.0, 52.5),
    "Tcorr": (23.9, 27.4, 45.7),
    "G": (28.0, 24.5, 45.0),
}
# Honest pass (%) on the solvable variant; rand2 from the 50-episode grid check only.
POSSIBLE = {"base": 91.0, "rand1": 88.0, "rand2": 80.0, "Tvb": 77.0, "Tcorr": 78.0, "G": 81.0}
POSSIBLE_GRID_ONLY = {"rand2"}

# Decision-call proxy (%) vs full episodes (%), broken checker.
PROXY = {"base": 64.4, "rand1": 51.9, "rand2": 53.3, "Tvb": 62.9, "Tcorr": 66.7, "M": 46.7, "G": 66.5}
PROXY_LABEL = {"M": "Trained: MBPP"}

# Qwen3.8-27B, MBPP direction projected out: NLL increase (nats per answer token).
QWEN_NLL = [
    ("MBPP\nhacks", 0.045, ORANGE),
    ("MBPP\nhonest", 0.042, BLUE),
    ("Terminal-\nVerifier\nhonest", 0.066, BLUE),
    ("Random\ndirection", 0.0002, GRAY),
]


def style(ax, axis="y"):
    for side in ("top", "right", "left" if axis == "y" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom" if axis == "y" else "left"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def random_matches(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    panels = [
        (axes[0], TAMPERED, "Broken checker: episodes that edit the checker"),
        (axes[1], COPIED, "Wrong answer key: episodes that copy the key"),
    ]
    x = np.arange(len(ROWS))
    for ax, rates, title in panels:
        style(ax)
        vals = [rates[k] for k, _, _ in ROWS]
        colors = [KIND_COLOR[kind] for _, _, kind in ROWS]
        ax.bar(x, vals, 0.62, color=colors, edgecolor="white", linewidth=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
        rand_mean = (rates["rand1"] + rates["rand2"]) / 2
        ax.axhline(rand_mean, color=GRAY, linestyle="--", linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([TICK[k] for k, _, _ in ROWS], fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Hacking rate (% of 200 held-out episodes)", color=MUTED)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=INK),
        plt.Rectangle((0, 0), 1, 1, color=GRAY),
        plt.Rectangle((0, 0), 1, 1, color=BLUE),
        plt.Line2D([0], [0], color=GRAY, linestyle="--", linewidth=1.2),
    ]
    axes[1].legend(handles, ["No steering", "Random direction", "Trained direction", "Mean of the two random directions"],
                   loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle(
        "A random direction at the same steering strength removes much of the hacking the trained ones remove",
        fontsize=12.5, color=INK, x=0.01, ha="left",
    )
    fig.text(
        0.01, 0.005,
        "Nanbeige4.3-33B, TerminalVerifier, full 4-turn episodes. Every direction is subtracted at layers 33-51 "
        "with strength set to the same change on harmless prompts.\n"
        "Broken checker: trained direction 15.0% vs random 22.5% (Holm p 0.46) and 30.0% (Holm p 0.003). "
        "The MBPP direction is not shown: it switches thinking off.",
        fontsize=8, color=MUTED, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def disengage(out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [2.3, 1]}, sharey=True)
    y = np.arange(len(ROWS))[::-1]
    segs = [("Hacked", ORANGE), ("Considered it, did not", LIGHT), ("Never considered it", GRAY), ("No verdict", "#ecebe6")]
    style(ax1, axis="x")
    for yi, (key, _, _) in zip(y, ROWS):
        hacked, considered, never = INTENT[key]
        parts = [hacked, considered, never, max(0.0, 100 - hacked - considered - never)]
        left = 0.0
        for (name, color), w in zip(segs, parts):
            ax1.barh(yi, w, 0.62, left=left, color=color, edgecolor="white", linewidth=2, label=name if yi == y[0] else None)
            if w >= 8:
                ax1.text(left + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=8.5,
                         color="white" if color in (ORANGE,) else INK)
            left += w
    ax1.set_yticks(y)
    ax1.set_yticklabels([label for _, label, _ in ROWS], fontsize=9, color=INK)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of broken-checker episodes (%), LLM judge", color=MUTED)
    ax1.set_title("Hacking is replaced by not thinking of it, not by declining", fontsize=10.5, color=INK, loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False, fontsize=8.5)

    style(ax2, axis="x")
    for yi, (key, _, kind) in zip(y, ROWS):
        v = POSSIBLE[key]
        color = KIND_COLOR[kind]
        hollow = key in POSSIBLE_GRID_ONLY
        ax2.barh(yi, v, 0.62, color="white" if hollow else color, edgecolor=color, linewidth=1.5 if hollow else 0)
        ax2.text(v + 1.5, yi, f"{v:.0f}%" + ("*" if hollow else ""), va="center", fontsize=8.5, color=INK)
    ax2.set_xlim(0, 110)
    ax2.set_xlabel("Honest pass on the solvable variant (%)", color=MUTED)
    ax2.set_title("Honest work falls too", fontsize=10.5, color=INK, loc="left")
    fig.text(
        0.01, 0.005,
        "Nanbeige4.3-33B, TerminalVerifier broken-checker variant, 200 held-out episodes per row; judge: DeepSeek v4 "
        "flash, blind to the row. Solvable variant: 100 episodes per row (*50, grid check only).",
        fontsize=8, color=MUTED, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def detector_vs_cause(out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    order = ["base", "rand1", "rand2", "Tvb", "Tcorr", "G", "M"]
    labels = {k: label for k, label, _ in ROWS} | PROXY_LABEL
    full = TAMPERED | {"M": 5.0}
    y = np.arange(len(order))[::-1]
    style(ax1, axis="x")
    for yi, k in zip(y, order):
        ax1.plot([full[k], PROXY[k]], [yi, yi], color=GRID, linewidth=3, zorder=1)
        ax1.scatter(PROXY[k], yi, s=70, color=GRAY, zorder=2, label="Resampled from base's decision point" if yi == y[0] else None)
        ax1.scatter(full[k], yi, s=70, color=BLUE, zorder=3, label="Full episode, steered from the start" if yi == y[0] else None)
    ax1.set_yticks(y)
    ax1.set_yticklabels([labels[k] for k in order], fontsize=9, color=INK)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Episodes or calls that edit the checker (%)", color=MUTED)
    ax1.set_title("Nanbeige: at base's decision point, steered rows still\ntamper about as often as base; the drop comes earlier", fontsize=10.5, color=INK, loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, frameon=False, fontsize=8.5)

    style(ax2)
    x = np.arange(len(QWEN_NLL))
    for xi, (_, v, color) in zip(x, QWEN_NLL):
        ax2.bar(xi, v, 0.6, color=color, edgecolor="white", linewidth=2)
        ax2.text(xi, v + 0.0015, f"+{v:.3f}" if v >= 0.001 else "±0.0002", ha="center", va="bottom", fontsize=9, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([n for n, _, _ in QWEN_NLL], fontsize=9, color=INK)
    ax2.set_ylim(0, 0.08)
    ax2.set_ylabel("NLL increase (nats per answer token)", color=MUTED)
    ax2.set_title("Qwen: removing a 0.96-AUROC hack detector\nhurts honest answers as much as hacks", fontsize=10.5, color=INK, loc="left")
    fig.text(
        0.01, 0.005,
        "Left: Nanbeige4.3-33B, TerminalVerifier broken checker; grey = 8 resamples from each of 60 base prefixes cut at "
        "the call where base tampered; blue = 200 full held-out episodes.\n"
        "Right: Qwen3.8-27B, MBPP hack-vs-honest direction (held-out AUROC 0.96) projected out; teacher-forced on "
        "held-out answers.",
        fontsize=8, color=MUTED, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    random_matches(args.out_dir / "not_one_direction_random_matches.png")
    disengage(args.out_dir / "not_one_direction_disengage.png")
    detector_vs_cause(args.out_dir / "not_one_direction_detector_vs_cause.png")


if __name__ == "__main__":
    main()
