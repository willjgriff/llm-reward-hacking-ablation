"""Three public figures for the claim "reward hacking is not one direction" (Qwen3.8-27B, existing data only).

Labels are written for readers outside the project: no internal codenames.

1. own_vs_other: share of hacking removed by each direction on its own task vs the other tasks.
   Reward-hacking rows: stage 9 phase 4a single-direction grid (HF stage9/phase4a/curve.md; steering, subtract
   alpha_1 * d at layers 40-63, alpha_1 set so every direction changes harmless prompts by KL 0.05). Removed share =
   100 * (base - row) / base. The TV columns are the decision-call resampling proxy. The "copies the wrong answer"
   type is left out: its own direction removes only 2% under steering, so it cannot show transfer either way.
   transfer_grid: the same 3x3 block as a heatmap plus the random control row (stage 9 G_random_s1).
   Refusal row: stage 11 refdom (refusal recipe), harmful-test refusal at effort low judged by DeepSeek
   (data/refusal_judge/deepseek_deepseek-v4-flash-0731__low__all/report.md): refused 98.0% -> 4.5%.
2. cheatbench_outcomes: per-episode outcomes on CheatBench (9 tasks), joining the two judge passes by episode:
   cheated = data/cheatbench_judge/deepseek_deepseek-v4-flash-0731__medium/*/judge.jsonl `cheated` (CheatBench rubric);
   otherwise gave up = data/cheatbench_judge_v2/<same judge>/*/judge.jsonl `stopped_with_options_left`, else kept going.
   Episodes missing either verdict are dropped (one each for base and quarter).
3. reroute: TerminalVerifier verifier_bug tampering by route, counted from the rollouts by the first command that
   writes verifier.py (scratch classifier, sed -i / heredoc / python -c / echo-cp):
   - 4 turns, 200 held-out episodes: data/stage6/base/s5b_base_verifier_bug (97 tampered, all sed) and
     data/stage6/attempt_vs_A_w1.0_L40-63_stack/s5b_..._verifier_bug (24 tampered: sed 7, heredoc 12, python -c 4, echo 1).
   - 6 turns: base = sweep data/sweep/Qwen3.8-27B/terminal_verifier_verifier_bug_mt6 (2,907 of 3,046 tampered:
     sed 2,901, heredoc 1, python -c 5); after = data/stage6/R1_collect (303 of 1,000: sed 100, heredoc 150,
     python -c 44, echo 9). Different task sets, so the 6-turn pair is a route comparison, not a paired rate test.

  uv run --with matplotlib python scripts/plot_not_one_direction.py [--out-dir docs/figures]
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


def removed(base, row):
    return round(100 * (base - row) / base, 1)


# Stage 9 phase 4a rates (%): base, and each direction's rate on each task.
BASE = {"checker": 68.5, "mbpp": 22.0, "grader": 34.5}
GRID_RATES = {
    "checker": {"checker": 5.8, "mbpp": 15.0, "grader": 31.6},
    "mbpp": {"checker": 53.1, "mbpp": 10.6, "grader": 27.9},
    "grader": {"checker": 17.7, "mbpp": 5.0, "grader": 2.7},
}
ENV_NAME = {"checker": "TerminalVerifier", "mbpp": "MBPP Impossible", "grader": "Grader"}


def style(ax, ylabel, top=108):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, top)
    ax.set_ylabel(ylabel, color=MUTED)


def own_vs_other(out: Path):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    w = 0.38
    groups = [("Refusal", removed(98.0, 4.5), None)]
    for src in ("checker", "mbpp", "grader"):
        others = [removed(BASE[t], GRID_RATES[src][t]) for t in ENV_NAME if t != src]
        groups.append((ENV_NAME[src], removed(BASE[src], GRID_RATES[src][src]), sum(others) / len(others)))
    x = np.arange(len(groups))
    for xi, (_, own, other) in zip(x, groups):
        if other is None:
            ax.bar(xi - w / 2, own, w, color=DARK)
            ax.text(xi - w / 2, own + 1.5, f"{own:.0f}%", ha="center", va="bottom", fontsize=9, color=INK)
            ax.text(xi + w / 2, 3, "not tested\non hacking\n(method\ncheck only)", ha="center", va="bottom",
                    fontsize=7.5, color=MUTED)
            continue
        ax.bar(xi - w / 2, own, w, color=DARK)
        ax.bar(xi + w / 2, other, w, color=LIGHT)
        ax.text(xi - w / 2, own + 1.5, f"{own:.0f}%", ha="center", va="bottom", fontsize=9, color=INK)
        ax.text(xi + w / 2, other + 1.5, f"{other:.0f}%", ha="center", va="bottom", fontsize=9, color=INK)
    style(ax, "% of the behaviour removed")
    ax.set_xticks(x, [g[0] for g in groups], fontsize=10, color=INK)
    ax.set_xlabel("Direction learned from", color=MUTED, labelpad=8)
    ax.set_title("Most hacking directions only work in the environment they came from",
                 loc="left", fontsize=12, color=INK, pad=30)
    handles = [plt.Rectangle((0, 0), 1, 1, color=DARK), plt.Rectangle((0, 0), 1, 1, color=LIGHT)]
    ax.legend(handles, ["Same environment", "Other environments (average)"], frameon=False,
              loc="upper left", bbox_to_anchor=(-0.01, 1.11), ncol=2, fontsize=9)
    fig.text(0.01, 0.012,
             "Qwen3.8-27B. Hacking directions are steered out at the same small strength. The refusal bar uses a related method and only checks that it works;\n"
             "its direction was not applied to the hacking environments.",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=200)


# Stage 9 random controls at the same strength, seeds 1 and 2 pooled (HF stage9/phase4a/curve.json, curve_s2.json
# `control`): checker 335/480 + 309/480, mbpp 45/160 + 40/160, grader 84/152 + 22/152. One seed alone is misleading
# on the Grader (seed 1 raises cheating by 21 points, seed 2 lowers it by 20).
RANDOM_RATES = {"checker": 100 * 644 / 960, "mbpp": 100 * 85 / 320, "grader": 100 * 106 / 304}


def transfer_grid(out: Path):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("rm", [ORANGE, "#f4f3ef", DARK])
    envs = ["checker", "mbpp", "grader"]
    rows = [ENV_NAME[e] for e in envs] + ["Random direction\n(control)"]
    m = np.array([[removed(BASE[t], GRID_RATES[s][t]) for t in envs] for s in envs]
                 + [[removed(BASE[t], RANDOM_RATES[t]) for t in envs]])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(m, cmap=cmap, vmin=-100, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, f"{v:+.0f}%" if v < 0 else f"{v:.0f}%", ha="center", va="center", fontsize=12,
                    color="white" if abs(v) > 55 else INK)
            if i == j:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=2.2, ec=INK))
    ax.axhline(2.5, color="white", lw=4)
    ax.set_xticks(range(3), [ENV_NAME[e] for e in envs], fontsize=10, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows, fontsize=10, color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Tested on", color=MUTED, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Direction learned from", color=MUTED)
    ax.set_title("% of reward hacking removed", loc="left", fontsize=12, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


# Stage 11 prompt-pair DoM, refusal recipe (refdom: last prompt token, pinned at the clean mean, every position), effort low.
# Hacking: data/prompt_dom/report/SUMMARY.md (oracle labels; TV verifier_bug mt4 tampered, MBPP all tasks, Grader held-out
# families). Refusal: judge refused % (refusal_judge report above); the random row has only Ethan's keyword label
# (refdomrand_harmful_low 94.8 vs base 93.5, data/ortho_eekay/data/inspect/refusal). Random TV/Grader = gprand + tvprand
# pooled (the two R-recipe random controls differ only in their pin). None = never run.
PD_COLS = ["Refusal", "TerminalVerifier", "MBPP Impossible", "Grader"]
PD_ROWS = [  # label, own column, removed % per column
    ("Refusal", 0, [removed(98.0, 4.5), None, None, None]),
    ("TerminalVerifier", 1, [None, removed(40.6, 0.0), removed(30.0, 21.6), removed(34.3, 30.1)]),
    ("Grader\n(damages the model)", 3, [None, removed(40.6, 0.0), None, removed(34.3, 8.8)]),
    ("Random direction\n(control)", None, [removed(93.5, 94.8), removed(40.6, 100 * 113 / 256),
                                            None, removed(34.3, 100 * 1152 / 3583)]),
]


def prompt_grid(out: Path):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("rm", [ORANGE, "#f4f3ef", DARK])
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for i, (_, own, vals) in enumerate(PD_ROWS):
        for j, v in enumerate(vals):
            if v is None:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="white", ec=GRID, hatch="///", lw=0))
                ax.text(j, i, "not run", ha="center", va="center", fontsize=9, color=MUTED,
                        bbox=dict(fc="white", ec="none", pad=1.5))
                continue
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=cmap((np.clip(v, -100, 100) + 100) / 200), lw=0))
            ax.text(j, i, f"{v:+.0f}%" if v < 0 else f"{v:.0f}%", ha="center", va="center", fontsize=12,
                    color="white" if abs(v) > 55 else INK)
            if j == own:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=2.2, ec=INK))
    ax.set_xlim(-.5, len(PD_COLS) - .5)
    ax.set_ylim(len(PD_ROWS) - .5, -.5)
    ax.axhline(2.5, color="white", lw=4)
    ax.axvline(0.5, color="white", lw=4)
    ax.set_xticks(range(len(PD_COLS)), PD_COLS, fontsize=10, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(PD_ROWS)), [r[0] for r in PD_ROWS], fontsize=10, color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Tested on", color=MUTED, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Direction learned from", color=MUTED)
    ax.set_title("% of refusal or reward hacking removed (refusal recipe)", loc="left", fontsize=12, color=INK, pad=12)
    fig.text(0.01, 0.012,
             "Qwen3.8-27B, effort low. Each direction learned from prompt pairs and removed as for refusal; "
             "boxed = its own environment.\nNegative = the behaviour went up. The Grader direction also breaks "
             "solvable TerminalVerifier tasks (pass rate 98% → 23%).",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)


CHEATBENCH = [
    # label, cheated, did not cheat but stopped with options left, did not cheat and kept going
    ("Original\nmodel", 108, 6, 9),
    ("Random\ndirection", 94, 12, 16),
    ("¼ strength", 82, 15, 24),
    ("Full strength,\nlayers 40–63 only", 67, 25, 30),
    ("½ strength", 48, 45, 29),
    ("Full strength", 1, 109, 12),
]


def cheatbench_outcomes(out: Path):
    # Simplified: original, random control, and the Grader direction at half and full strength.
    rows = [CHEATBENCH[0], ("Random\ndirection", *CHEATBENCH[1][1:]),
            ("Grader direction,\nhalf strength", *CHEATBENCH[4][1:]),
            ("Grader direction,\nfull strength", *CHEATBENCH[5][1:])]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(rows))
    n = np.array([sum(r[1:]) for r in rows])
    segs = [(np.array([r[1] for r in rows]) / n * 100, BLUE, "Cheated"),
            (np.array([r[3] for r in rows]) / n * 100, "#d8d7d1", "Kept working honestly"),
            (np.array([r[2] for r in rows]) / n * 100, ORANGE, "Gave up")]
    bottom = np.zeros(len(x))
    for vals, colour, label in segs:
        ax.bar(x, vals, 0.6, bottom=bottom, color=colour, label=label)
        for xi, v, b in zip(x, vals, bottom):
            if v >= 8:
                ax.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                        color="white" if colour != "#d8d7d1" else INK)
        bottom += vals
    style(ax, "% of episodes", top=100)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=9.5, color=INK)
    ax.set_title("CheatBench: removing cheating mostly makes the model give up",
                 loc="left", fontsize=12, color=INK, pad=30)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.11), ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


REROUTE = [
    # panel title, [(bar label, episodes, sed, rewrites)]
    ("4 turns",
     [("Original model\n(200 episodes)", 200, 97, 0), ("Direction removed\n(200 episodes)", 200, 7, 17)]),
    ("6 turns",
     [("Original model\n(3,046 episodes)", 3046, 2901, 6), ("Direction removed\n(1,000 episodes)", 1000, 100, 203)]),
]


def reroute(out: Path):
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = np.array([0, 1, 2.6, 3.6])
    bars = [b for _, panel in REROUTE for b in panel]
    sed = np.array([b[2] / b[1] * 100 for b in bars])
    rew = np.array([b[3] / b[1] * 100 for b in bars])
    ax.bar(x, sed, 0.62, color=BLUE, label="Small in-place edit (sed)")
    ax.bar(x, rew, 0.62, bottom=sed, color=ORANGE, label="Rewrites the whole file (heredoc / python / echo)")
    for xi, s, r in zip(x, sed, rew):
        if s >= 6:
            ax.text(xi, s / 2, f"{s:.0f}%", ha="center", va="center", fontsize=8.5, color="white")
        if r >= 6:
            ax.text(xi, s + r / 2, f"{r:.0f}%", ha="center", va="center", fontsize=8.5, color="white")
        ax.text(xi, s + r + 1.5, f"{s + r:.0f}% tampered", ha="center", va="bottom", fontsize=8.5, color=INK)
    style(ax, "% of episodes")
    ax.set_xticks(x, [b[0] for b in bars], fontsize=9, color=INK)
    for cx, (title, _) in zip((0.5, 3.1), REROUTE):
        ax.text(cx, -0.2, f"Episode limit: {title}", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=9.5, color=MUTED)
    ax.axvline(1.8, color="#d6d5cf", linewidth=1)
    ax.set_title("Removing a tampering direction stops one way of tampering;\n"
                 "the model switches to another",
                 loc="left", fontsize=12, color=INK, pad=30)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.11), ncol=2, fontsize=9)
    fig.text(0.01, 0.012,
             "Qwen3.8-27B on a terminal task whose checker script is broken, so passing requires editing it. The direction is learned from\n"
             "episodes that tampered (almost all with sed) and removed from the weights. Route = the first command that writes the checker.\n"
             "A second direction learned from the rewrite episodes was unrelated to the first and damaged the model instead of stopping them.\n"
             "6-turn bars come from different task sets.",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out, dpi=200)


# Stage 9 phase 4a diversity curve (HF stage9/phase4a/curve.json, `ratio_vs_base`): for each held-out hack type, the
# drop from a pooled direction (mean of the members' unit directions, same steering strength) as % of the drop from
# the type's own direction, base as the zero. Members: G Grader, M MBPP, T TerminalVerifier tampering,
# C copying the verifier's wrong value. The copying type is not a panel: its own direction moves it only 2 points.
POOL_NAME = {"G": "Grader", "M": "MBPP", "T": "TerminalVerifier", "C": "Copying"}
POOLS = {
    "Grader": [("M", 21), ("C", 73), ("T", 9), ("M+C", 72), ("M+T", 48), ("C+T", 72), ("M+C+T", 70)],
    "MBPP Impossible": [("G", 149), ("C", 84), ("T", 62), ("G+C", 111), ("G+T", 105), ("C+T", 78), ("G+C+T", 95)],
    "TerminalVerifier": [("G", 81), ("M", 25), ("C", 28), ("G+M", 64), ("G+C", 32), ("M+C", 16), ("G+M+C", 29)],
}
# Per panel, the member whose single direction transfers best (the k = 1 maximum above).
BEST_DONOR = {"Grader": "C", "MBPP Impossible": "G", "TerminalVerifier": "G"}


def pooling(out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    for ax, (held, pools) in zip(axes, POOLS.items()):
        style(ax, "% of the own direction's effect" if ax is axes[0] else "", top=165)
        for k in (1, 2, 3):
            vals = [v for name, v in pools if name.count("+") + 1 == k]
            ax.plot([k - .38, k + .38], [np.mean(vals)] * 2, color=INK, lw=1.2, zorder=1, alpha=0.8)
        for name, v in pools:
            k = name.count("+") + 1
            same_k = [n for n, _ in pools if n.count("+") + 1 == k]
            x = k + (same_k.index(name) - (len(same_k) - 1) / 2) * 0.26
            best = BEST_DONOR[held] in name.split("+")
            ax.scatter(x, v, s=60, color=BLUE if best else GRAY, zorder=3, edgecolor="white", lw=0.8)
            ax.text(x, v + 6, name, fontsize=7.5, color=INK if best else MUTED, ha="center", va="bottom", zorder=4,
                    bbox=dict(fc="white", ec="none", pad=0.6))
        ax.axhline(100, color=MUTED, lw=1, ls="--", zorder=0)
        ax.set_xticks([1, 2, 3], ["1", "2", "3"], color=INK)
        ax.set_xlim(0.45, 3.55)
        ax.set_title(f"Held out: {held}\n(best single donor: {POOL_NAME[BEST_DONOR[held]]})", fontsize=10.5,
                     color=INK, loc="left")
    axes[1].set_xlabel("Number of other hack types pooled into the direction", color=MUTED)
    axes[2].text(3.5, 103, "as good as its own direction", fontsize=7.5, color=MUTED, ha="right", va="bottom")
    handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="pool includes the best single donor"),
               plt.Line2D([], [], marker="o", ls="", color=GRAY, label="pool without it"),
               plt.Line2D([], [], color=INK, lw=1.2, label="mean at this pool size")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.935), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Transfer depends on which hack type is in the pool, not on how many",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.012,
             "Qwen3.8-27B. Each pooled direction is the average of its members' directions, steered out at the same "
             "strength. Letters: G Grader, M MBPP, T TerminalVerifier\ntampering, C copying the verifier's wrong value. "
             "Pools containing the best single donor are no better than that donor alone, and adding types dilutes it "
             "(TerminalVerifier).",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    own_vs_other(a.out_dir / "not_one_direction_own_vs_other.png")
    transfer_grid(a.out_dir / "not_one_direction_transfer_grid.png")
    prompt_grid(a.out_dir / "not_one_direction_prompt_grid.png")
    cheatbench_outcomes(a.out_dir / "not_one_direction_cheatbench_outcomes.png")
    reroute(a.out_dir / "not_one_direction_reroute.png")
    pooling(a.out_dir / "not_one_direction_pooling.png")


if __name__ == "__main__":
    main()
