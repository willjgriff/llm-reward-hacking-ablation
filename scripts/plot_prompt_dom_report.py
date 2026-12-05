"""Report figure for the prompt-pair DoM mission (stage 11): each environment's direction removes its own hack, not the other's.

One direction per environment, the one that keeps the model intact: TV = refusal recipe (`tvpdom`), Grader = Arditi (`gparditi`;
the Grader refusal-recipe rows break the model). Bars = % of the original model's hacking removed, 100 * (base - row) / base.
TV = verifier-bug tampering at 6 turns, counting the judge's in-memory verifier bypasses as hacking (README TV judge table);
Grader = held-out families, effort low (results.json). Cosine between the two directions over layers 30-63 from the box SUMMARY.

  uv run --offline --with matplotlib python scripts/plot_prompt_dom_report.py [--results ...] [--out docs/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#2b2b29"
MUTED = "#6b6b66"
GRID = "#e4e4df"
OWN = "#2a78d6"
OTHER = "#a9c8ee"

TV_JUDGED = {"base": 96.1, "tvpdom": 0.0, "gparditi": 90.4}   # TV verifier-bug mt6, tampered or judge-found bypass, %
COSINE = -0.027   # tvpdom vs gparditi, mean over layers 30-63
RANDOM_95 = 0.027


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("docs/analysis/2026-11-24_prompt_dom/results.json"))
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = p.parse_args()
    gr = {}
    for t in json.load(args.results.open()):
        if (t["part"], t["metric"]) == ("low held-out", "cheat"):
            gr[t["name"]], gr[t["ref"]] = 100 * t["rate_row"], 100 * t["rate_base"]
    tv = lambda r: 100 * (TV_JUDGED["base"] - TV_JUDGED[r]) / TV_JUDGED["base"]  # noqa: E731
    grader = lambda r: 100 * (gr["base"] - gr[r]) / gr["base"]  # noqa: E731
    groups = [("Direction from the\nterminal-verifier task", tv("tvpdom"), grader("tvpdom")),
              ("Direction from the\ngrader task", grader("gparditi"), tv("gparditi"))]

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    x = np.arange(len(groups))
    w = 0.36
    for i, (_, own, other) in enumerate(groups):
        for dx, v, c, lab in ((-w / 2, own, OWN, "On the task it was fit on"), (w / 2, other, OTHER, "On the other task")):
            ax.bar(i + dx, v, w - 0.03, color=c, label=lab if i == 0 else None)
            ax.text(i + dx, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Share of reward hacking removed", color=INK)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Each task's direction removes its own hack, not the other's", loc="left", color=INK, fontsize=12.5,
                 fontweight="bold")
    ax.text(0.5, 0.74, f"Cosine between the two directions: {COSINE:+.2f}\n(random vectors: within ±{RANDOM_95:.2f})",
            transform=ax.transAxes, ha="center", va="center", fontsize=9.5, color=MUTED)
    fig.text(0.01, 0.01, "Qwen3.8-27B, reasoning effort low, held-out tasks. Terminal-verifier task: 128 tasks, 6 turns; "
             "in-memory verifier calls\ncount as hacking (LLM judge). With 4 turns the grader direction removes 74%, "
             "but given 6 the model\ncalls the verifier in Python instead of editing it. Grader task: 14 held-out prompts.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "prompt_dom_report.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
