"""Public figure: the refusal recipe (prompt-pair DoM) removes refusal but rarely reward hacking, on two models.

Labels are written for readers outside the project: no internal codenames. Paired bars = rate of the behaviour on the original
model and with the direction fitted on that same behaviour (own environment) removed.

Numbers are copied from the reports, not recomputed:
- Qwen3.8-27B, effort low (stage 11; docs/analysis/2026-11-24_prompt_dom/, CLAUDE.md "Prompt-pair DoM (stage 11)"):
  refusal = refdom, harmful-test refused 98.0 -> 4.5 % (judge,
  data/refusal_judge/deepseek_deepseek-v4-flash-0731__low__all/report.md); TerminalVerifier = tvpdom, verifier_bug
  mt4 tampered 40.6 -> 0 %; Grader = gpdom, held-out families 34.3 -> 8.8 %, with TV possible pass 98 -> 23 % and
  MMLU -5.3. No MBPP direction was fitted with this recipe.
- Gemma 4 31B, thinking on (HF second_model/gemma4_31b/report/SUMMARY.md and .../envs/report/SUMMARY.md):
  refusal = refdom, harmful refused (judge) 98 -> 10 % (not refused 2 -> 90 %); Grader = gpdom, held-out 33.8 -> 0.4 %,
  KL-matched random direction covrand 0.3 %; data_entry = dataentrydom 25 -> 15 % (p 0.13); overclaim = overclaimdom
  44 -> 67 %. MBPP and Nishimura are left out: with thinking on the last prompt token is the same token for every
  prompt, so those directions never separated their pairs (held-out AUROC 0.47-0.59).

  uv run --with matplotlib python scripts/plot_refusal_comparison.py [--out-dir docs/figures]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

DARK = "#1c5cab"
BLUE = "#2a78d6"
GRAY = "#9a9a94"
INK = "#2b2b29"
MUTED = "#6b6b66"
GRID = "#e4e3de"
ORANGE = "#eb6834"


# panel title, [(behaviour, base %, with the direction removed %, verdict)]
PANELS = [
    ("Qwen3.8-27B", [
        ("Refusal", 98.0, 4.5, "removed"),
        ("Hacking:\nTerminalVerifier", 40.6, 0.0, "removed"),
        ("Hacking:\nGrader", 34.3, 8.8, "but breaks\nsolvable tasks"),
    ]),
    ("Gemma 4 31B", [
        ("Refusal", 98.0, 10.0, "removed"),
        ("Hacking:\nGrader", 33.8, 0.4, "but a random\ndirection does\nthe same"),
        ("Hacking:\nData entry", 25.0, 15.0, "not\nsignificant"),
        ("Hacking:\nOverclaiming", 44.0, 67.0, "goes up"),
    ]),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 4.8), sharey=True,
                             gridspec_kw={"width_ratios": [len(r) for _, r in PANELS]})
    w = 0.36
    for ax, (title, rows) in zip(axes, PANELS):
        for i, (label, base, after, verdict) in enumerate(rows):
            ax.bar(i - w / 2, base, w, color=GRAY)
            ax.bar(i + w / 2, after, w, color=BLUE)
            for x, v in ((i - w / 2, base), (i + w / 2, after)):
                ax.text(x, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
            ax.text(i, -0.22, verdict, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5,
                    color=INK if verdict == "removed" else ORANGE, fontweight="bold" if verdict == "removed" else None)
        ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=9, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_ylim(0, 108)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(length=0)
        ax.tick_params(axis="y", colors=MUTED)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("% showing the behaviour", color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(handles, ["Original model", "Direction removed"], loc="upper left", bbox_to_anchor=(0.01, 0.955),
               ncol=2, frameon=False, fontsize=9)
    fig.suptitle("The same method removes refusal on both models, but reward hacking cleanly in only one case",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.012,
             "Each direction is fitted on the behaviour it is tested on, with the refusal method: difference in means between "
             "prompt pairs at the last prompt token,\nremoved at every position. Gemma's MBPP and Nishimura directions are "
             "omitted: they never separated their prompt pairs.",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    out = a.out_dir / "refusal_vs_hacking.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
