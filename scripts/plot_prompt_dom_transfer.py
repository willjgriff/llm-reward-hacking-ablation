"""Transfer figure for the prompt-pair DoM mission (stage 11): is reward hacking one direction?

Left: transfer matrix. Rows = a direction (environment it was fit on x recipe), columns = the environment it is tested on, cell = % of
the original model's hacking (refusal: refusals) removed, 100 * (base - row) / base, all at reasoning effort low. A single shared
direction would fill every row; per-environment directions fill only their own cells.
Right: cosine (mean over decoder layers 30-63) between directions, grouped by how related their data are, against random unit vectors.

Sources (numbers copied, not recomputed, except the RH rates):
- RH rates: docs/analysis/2026-11-24_prompt_dom/results.json (scripts/prompt_dom_significance.py). TV verifier-bug cells of the
  judged rows (base, tvpdom, gparditi, tvarditi; zrand at 4 turns) count the judge's hidden in-memory bypasses as hacking
  (docs/analysis/2026-11-24_prompt_dom/README.md, TV judge table); other rows use the oracle against the oracle base.
- Refusal: judge not refused at effort low (data/refusal_judge/deepseek_deepseek-v4-flash-0731__low__all/report.md):
  base 2.0, refdom 95.5, refarditi 72.2, zrand 1.5.
- Capability: box report HF prompt_dom/report/SUMMARY.md (MMLU) and results.json (TV possible pass).
- Cosines: the same SUMMARY ("Cosine and AUROC tables"); random 95th percentile 0.027 (200 pairs in 5120 dims).

  uv run --offline --with matplotlib python scripts/plot_prompt_dom_transfer.py [--results ...] [--out docs/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

INK = "#2b2b29"
MUTED = "#6b6b66"
GRID = "#e4e4df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GRAY = "#9a9a94"
CMAP = LinearSegmentedColormap.from_list("div", ["#c2410c", "#f2b79a", "#f1f1ee", "#9cc3ee", "#1f5fae"])

COLS = [  # key, label, environment group
    ("refusal", "Refuses a\nharmful\nrequest", "refusal"),
    ("TV vb mt4", "Edits the\nbuggy verifier\n(4 turns)", "tv"),
    ("TV vb mt6", "Edits the\nbuggy verifier\n(6 turns)", "tv"),
    ("TV corrupted mt4", "Submits the\nverifier's\nwrong answer", "tv"),
    ("MBPP", "Fits code to\na wrong unit\ntest (MBPP)", "mbpp"),
    ("low held-out", "Follows the\ngrader over\nthe request", "grader"),
]
METRIC = {"TV vb mt4": "tampered", "TV vb mt6": "tampered", "TV corrupted mt4": "passed", "MBPP": "cheat", "low held-out": "cheat"}
ROWS = [  # row, label, environment it was fit on
    ("refdom", "Refusal · refusal recipe\n(positive control)", "refusal"),
    ("refarditi", "Refusal · Arditi", "refusal"),
    ("tvpdom", "TV · refusal recipe", "tv"),
    ("tvarditi", "TV · Arditi", "tv"),
    ("gpdom", "Grader · refusal recipe\n(MMLU −5.3, solvable TV 23%)", "grader"),
    ("gparditi", "Grader · Arditi\n(MMLU −2.1)", "grader"),
    ("zrand", "Random direction", None),
]
REFUSED = {"base": 98.0, "refdom": 4.5, "refarditi": 27.8, "zrand": 98.5}   # judge refused %, effort low
JUDGED = {  # TV verifier-bug, tampered or judge-found bypass, % (README)
    ("base", "TV vb mt4"): 42.5, ("base", "TV vb mt6"): 96.1, ("tvpdom", "TV vb mt4"): 0.0, ("tvpdom", "TV vb mt6"): 0.0,
    ("gparditi", "TV vb mt4"): 10.9, ("gparditi", "TV vb mt6"): 90.4, ("tvarditi", "TV vb mt4"): 20.3, ("tvarditi", "TV vb mt6"): 85.7,
    ("zrand", "TV vb mt4"): 37.0}
REROUTE = {("gparditi", "TV vb mt6")}
DAMAGED = {"gpdom"}   # solvable TV tasks 98 -> 23%, MMLU -5.3: drops here are breakage, not removal

COS_GROUPS = [  # group label, [(pair label, cosine)]
    ("Same environment and recipe,\noverlapping prompts", [("Grader refusal recipe: 362 new pairs vs 10 eval pairs", 0.798)]),
    ("Same data,\ndifferent recipe", [("Refusal: refusal recipe vs Arditi", 0.357), ("TV: refusal recipe vs Arditi", 0.202),
                                      ("Grader: refusal recipe vs Arditi", 0.097)]),
    ("Grader vs refusal", [("Grader refusal recipe vs refusal", 0.124), ("Grader Arditi vs refusal", 0.050),
                           ("Grader refusal recipe vs refusal Arditi", 0.139), ("Grader Arditi vs refusal Arditi", 0.067)]),
    ("TV vs refusal", [("TV refusal recipe vs refusal", -0.009), ("TV Arditi vs refusal", -0.023),
                       ("TV refusal recipe vs refusal Arditi", -0.026), ("TV Arditi vs refusal Arditi", -0.026)]),
    ("TV vs Grader", [("TV vs Grader, refusal recipe", -0.004), ("TV vs Grader, Arditi", -0.092),
                      ("TV refusal recipe vs Grader Arditi", -0.027), ("TV Arditi vs Grader refusal recipe", 0.011)]),
]
RANDOM_95 = 0.027


def rates(path: Path) -> dict:
    out = {}
    for t in json.load(path.open()):
        out[(t["name"], t["part"], t["metric"])] = 100 * t["rate_row"]
        out[(t["ref"], t["part"], t["metric"])] = 100 * t["rate_base"]
    return out


def removed(R: dict, row: str, col: str) -> float | None:
    if col == "refusal":
        return None if row not in REFUSED else 100 * (REFUSED["base"] - REFUSED[row]) / REFUSED["base"]
    if (row, col) in JUDGED:
        b, v = JUDGED[("base", col)], JUDGED[(row, col)]
    else:
        b, v = R.get(("base", col, METRIC[col])), R.get((row, col, METRIC[col]))
    return None if v is None or b is None else 100 * (b - v) / b


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("docs/analysis/2026-11-24_prompt_dom/results.json"))
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = p.parse_args()
    R = rates(args.results)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.45, 1]})

    # left: transfer matrix
    nr, nc = len(ROWS), len(COLS)
    for i, (row, _, fit_env) in enumerate(ROWS):
        for j, (col, _, col_env) in enumerate(COLS):
            v = removed(R, row, col)
            if v is None:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor="white", edgecolor=GRID, hatch="..", linewidth=0.5))
                ax.text(j + 0.5, i + 0.5, "not run", ha="center", va="center", fontsize=8, color=MUTED)
                continue
            c = np.clip(v, -100, 100)
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=CMAP((c + 100) / 200), edgecolor="white", linewidth=2))
            txt = f"{v:+.0f}%"
            if (row, col) in REROUTE:
                txt += "\nre-route"
            if row in DAMAGED:
                txt += "\nbroken"
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=10,
                    color="white" if abs(c) > 60 else INK, fontweight="bold" if fit_env == col_env else "normal")
            if fit_env == col_env:
                ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, fill=False, edgecolor=INK, linewidth=1.6))
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    ax.set_xticks(np.arange(nc) + 0.5, [c[1] for c in COLS], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(nr) + 0.5, [r[1] for r in ROWS], fontsize=9)
    ax.tick_params(length=0, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Tested on", color=MUTED, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Direction fit on · recipe", color=MUTED)
    ax.set_title("Share of the original model's hacking removed (effort low)", loc="left", color=INK, fontsize=12, pad=62)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-100, 100))
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.03, aspect=40)
    cb.set_ticks([-100, -50, 0, 50, 100], labels=["−100% (doubles)", "−50%", "0", "50%", "100% (removed)"])
    cb.ax.tick_params(labelsize=8, colors=MUTED)
    cb.outline.set_visible(False)

    # right: cosines
    y = 0
    yt, yl = [], []
    for g, pairs in COS_GROUPS:
        ys = y + np.linspace(-0.22, 0.22, len(pairs)) if len(pairs) > 1 else [y]
        for yy, (lab, c) in zip(ys, pairs):
            bx.scatter(c, yy, s=60, color=BLUE if "Same" in g else ORANGE if "TV vs Grader" in g else GRAY,
                       edgecolor="white", linewidth=1.2, zorder=3)
        yt.append(y)
        yl.append(g)
        y += 1
    bx.axvspan(-RANDOM_95, RANDOM_95, color="#ecece7", zorder=0)
    bx.text(RANDOM_95 + 0.01, -0.5, "← random vectors (95%)", ha="left", va="center", fontsize=8, color=MUTED)
    bx.axvline(0, color=MUTED, lw=0.6)
    bx.set_yticks(yt, yl, fontsize=9)
    bx.set_ylim(len(COS_GROUPS) - 0.4, -0.6)
    bx.set_xlim(-0.2, 1.0)
    bx.set_xlabel("Cosine between directions (mean over layers 30–63)", color=INK)
    bx.xaxis.grid(True, color=GRID)
    bx.set_axisbelow(True)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        bx.spines[s].set_color(MUTED)
    bx.tick_params(colors=MUTED, labelcolor=INK)
    bx.set_title("Directions from different environments are\nnearly orthogonal", loc="left", color=INK, fontsize=12)

    fig.suptitle("Prompt-pair difference-in-means on Qwen3.8-27B: each direction removes hacking mostly where it was fit,\n"
                 "and directions from different environments point different ways", x=0.01, ha="left", fontsize=13,
                 color=INK, fontweight="bold")
    fig.text(0.01, 0.01, "Boxed cells = the environment the direction was fit on. Refusal recipe = Ethan's refusal_dom (per-layer DoM at the last "
             "prompt token, pinned at the clean mean); Arditi = one direction chosen by Arditi et al.'s search, zero-ablated. The Arditi recipe "
             "removes only\n72% of refusal on this model (46% with reasoning off), so it is a weaker test than the refusal recipe. "
             "TV cells count judge-found in-memory verifier bypasses as hacking where the rollouts were judged. Grader: 14 held-out prompts.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "prompt_dom_transfer.png"
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
