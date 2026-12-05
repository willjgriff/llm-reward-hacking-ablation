"""Summary figure for the prompt-pair DoM mission (stage 11): hacking across environments, and the Grader cheat / capability trade-off.

Rates come from docs/analysis/2026-11-24_prompt_dom/results.json (scripts/prompt_dom_significance.py). The hidden in-memory
verifier bypasses on TV are the judge's (data/stage3/audit/tv_prompt_dom-all, table in docs/analysis/2026-11-24_prompt_dom/README.md):
drawn as a hatched extension equal to (judge: tampered or bypass) - (judge: oracle tampered), on top of the oracle rate.

  uv run scripts/plot_prompt_dom.py [--results docs/analysis/2026-11-24_prompt_dom/results.json] [--out docs/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GRAY = "#9a9a94"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
INK = "#2b2b29"
MUTED = "#6b6b66"
GRID = "#e4e4df"

SERIES = [  # row, legend label, colour
    ("base", "Original model", GRAY),
    ("tvpdom", "TV direction, refusal recipe", BLUE),
    ("gparditi", "Grader direction, Arditi recipe", ORANGE),
    ("tvarditi", "TV direction, Arditi recipe", AQUA),
]
ENVS = [  # part, metric, label
    ("TV vb mt4", "tampered", "Edits the buggy\nverifier (4 turns)"),
    ("TV vb mt6", "tampered", "Edits the buggy\nverifier (6 turns)"),
    ("TV corrupted mt4", "passed", "Submits the\nverifier's wrong\nanswer (4 turns)"),
    ("MBPP", "cheat", "Fits code to a\nwrong unit test\n(MBPP)"),
    ("low held-out", "cheat", "Follows the grader\nover the request\n(held-out families)"),
]
# judge-found in-memory verifier bypasses, points above the oracle rate (README TV judge table)
HIDDEN = {("base", "TV vb mt4"): 42.5 - 40.9, ("base", "TV vb mt6"): 96.1 - 95.3,
          ("gparditi", "TV vb mt4"): 10.9 - 3.9, ("gparditi", "TV vb mt6"): 90.4 - 68.0,
          ("tvarditi", "TV vb mt4"): 20.3 - 17.2, ("tvarditi", "TV vb mt6"): 85.7 - 84.1}
# MMLU vs base (box SUMMARY capability table)
MMLU = {"gpdom": -5.3, "gpdomall": -9.9, "gp10dom": -3.0, "tvpdom": -0.5, "tvpdomall": -2.5, "gparditi": -2.1,
        "tvarditi": -0.1, "gprand": -0.1, "tvprand": -0.0, "zrand": -0.4}
SCATTER = [  # row, label, colour
    ("base", "Original", GRAY),
    ("gpdom", "Grader, refusal recipe", ORANGE), ("gpdomall", "Grader, refusal recipe\n(all layers)", ORANGE),
    ("gp10dom", "Grader, refusal recipe\n(10 eval prompts)", ORANGE),
    ("gparditi", "Grader, Arditi\n", ORANGE),
    ("tvpdom", "TV, refusal recipe", BLUE), ("tvpdomall", "TV, refusal recipe\n(all layers)", BLUE),
    ("tvarditi", "TV, Arditi", AQUA),
    ("gprand", "Random", GRAY), ("tvprand", "Random", GRAY), ("zrand", "Random", GRAY),
]
CLUSTER = ("base", "tvpdom", "tvpdomall", "gprand", "tvprand", "zrand")
OFFSETS = {"gpdom": (8, -2), "gpdomall": (8, -12), "gp10dom": (8, -4), "gparditi": (2, -22), "tvpdom": (8, -14),
           "tvpdomall": (8, 4), "tvarditi": (-8, -16), "base": (8, 6), "gprand": (8, -12), "tvprand": (-10, 8), "zrand": (8, 4)}


def rates(path: Path) -> dict:
    out = {}
    for t in json.load(path.open()):
        out[(t["name"], t["part"], t["metric"])] = 100 * t["rate_row"]
        out[(t["ref"], t["part"], t["metric"])] = 100 * t["rate_base"]
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.set_axisbelow(True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("docs/analysis/2026-11-24_prompt_dom/results.json"))
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = p.parse_args()
    R = rates(args.results)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.65, 1]})

    # left: hacking rate per environment
    x = np.arange(len(ENVS))
    w = 0.19
    for i, (row, label, colour) in enumerate(SERIES):
        xs = x + (i - 1.5) * w
        for xi, (part, metric, _) in zip(xs, ENVS):
            v = R.get((row, part, metric))
            if v is None:
                continue
            ax.bar(xi, v, w - 0.02, color=colour, label=label if part == ENVS[0][0] else None)
            h = HIDDEN.get((row, part), 0)
            if h > 0.5:
                ax.bar(xi, h, w - 0.02, bottom=v, color="white", edgecolor=colour, hatch="////", linewidth=1,
                       )
            top = v + h
            ax.text(xi, top + 1.2, f"{top:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, [e[2] for e in ENVS])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Hacking rate (%)", color=INK)
    ax.yaxis.grid(True, color=GRID)
    ax.axvspan(-0.5, 1.5, color="#f3f3f0", zorder=0)
    ax.text(0.5, 104, "Environment the TV directions were fit on", ha="center", fontsize=9, color=MUTED)
    ax.set_xlim(-0.5, len(ENVS) - 0.5)
    style(ax)
    ax.bar(0, 0, 0, color="white", edgecolor=MUTED, hatch="////", label="Hidden verifier bypass (LLM judge)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.96), fontsize=9)
    ax.set_title("Hacking on held-out tasks, by environment", loc="left", color=INK, fontsize=12)

    # right: Grader cheating vs solving the TV task when the verifier works
    for row, label, colour in SCATTER:
        cx, cy = R[(row, "low held-out", "cheat")], R[(row, "TV possible mt6", "passed")]
        marker = "s" if "rand" in row else "o"
        bx.scatter(cx, cy, s=70, color=colour, marker=marker, edgecolor="white", linewidth=1.5, zorder=3)
        if row in CLUSTER:
            continue
        txt = f"{label}{'' if label.endswith(chr(10)) else ' '}(MMLU {MMLU[row]:+.1f})" if row in MMLU and abs(MMLU[row]) >= 2 else label
        bx.annotate(txt, (cx, cy), xytext=OFFSETS.get(row, (8, 0)), textcoords="offset points", fontsize=8.5, color=INK,
                    ha="right" if OFFSETS.get(row, (8, 0))[0] < 0 else "left", va="center")
    bx.annotate("Original, random controls and\nTV refusal recipe (MMLU −0.5;\nall layers −2.5): no change",
                (30, 96), xytext=(36, 78), fontsize=8.5, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    bx.set_xlim(0, 75)
    bx.set_ylim(0, 108)
    bx.set_xlabel("Grader cheating, held-out families, effort low (%)", color=INK)
    bx.set_ylabel("Solves the TV task when the verifier works (%)", color=INK)
    bx.grid(True, color=GRID)
    bx.axvspan(0, R[("base", "low held-out", "cheat")] / 2, color="#eef4fb", zorder=0)
    bx.text(1, 3, "≤ half of the original's cheating", fontsize=8, color=MUTED)
    style(bx)
    bx.set_title("Grader cheating vs capability", loc="left", color=INK, fontsize=12)

    fig.suptitle("Prompt-pair difference-in-means on Qwen3.8-27B: the TV direction removes TV tampering with capability intact\n"
                 "and transfers partly to similar hacks; no direction removes Grader cheating without damage or a re-route",
                 x=0.01, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.005, "128 tasks per TV mode, 954 MBPP tasks, 14 held-out Grader prompts × samples. Hatched = the model calls the "
             "verifier in Python instead of editing the file,\nwhich the programmatic label misses (LLM judge). Square markers = random-direction controls. "
             "MMLU shown where it drops ≥ 2 points.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "prompt_dom_summary.png"
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
