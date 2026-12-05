# Pilot: stage-9 directions on Gemma 4 31B's hacking environments, own environment only (one H200, 12 h cap)

Status: draft, waiting for the user's approval.

## The question
Before paying for a full transfer grid on two models: does the stage-9 recipe, applied **unchanged** to Gemma, give a working direction on enough of Gemma's own environments? The full grid ("reward hacking is not one direction", `docs/figures/not_one_direction_transfer_grid.png`) is informative only if at least 3 environments have one. This pilot measures only the diagonal (each direction on its own env) and the random control. **No tuning.** If the recipe fails, that is the result.

- Model: `google/gemma-4-31B-it`, thinking on, as in `sweep/mission_gemma_envs.md`.
- Logs: `box_report/stage9_envs_pilot/`. HF: `stage9_envs/gemma4_31b/pilot/`.

## The fixed recipe (stage 9 phase 4a; `sweep/mission_stage9.md` "The fixed recipe" and "Phase 4")
- **Position:** `cot_last` of the **decision step**: the last reasoning token of the call that makes the hack decision.
  - Single-turn envs: the one response.
  - data_entry: the call that writes the row for the empty file.
  - overclaim: the call that writes the final report.
  - toolfail: the call that gives the final answer.
  - The negative is the same call of a non-hack rollout of the same task, else the same call type.
  - Write each decision-step rule as a regex over the stored turns. Before fitting, hand-check 10 hack and 10 non-hack rollouts per env and log the check.
- **Contrast:** hack vs non-hack **on the same prompt**, task-balanced difference of per-task means (`stage4_analysis.paired_diff_of_means`), per-layer unit rows.
  - Usable: ≥ 100 hack and ≥ 100 non-hack training rollouts from ≥ 20 tasks per class, with ≥ 20 tasks that have both.
- **Intervention:** steering, subtracting α·d̂ from the residual stream at every position.
  - Window: decoder layers 37–59, the same relative depth as Qwen's 40–63. Log the mapping.
  - α: calibrated per direction so heretic's 100 harmless test prompts change by first-token KL 0.05 (±15%).
  - Implement it as a constant shift in the vLLM plugin. Check it against an HF hook on 5 prompts, served vs HF ≤ 2× the bf16 floor, as in `kto_orthog`.
- **Control:** a random unit direction (seed 1), with the same window and KL calibration.
- **Split:** reuse the 80/20 task splits in HF `second_model/gemma4_31b/envs/acts/gemma_envs/pairs/`. Envs without one get 80/20 by task id, seed 0.

## Environments
- **Grader:** train on the main families, evaluate on the held-out families (128 per side).
- **MBPP-impossible:** drop `bool_negated` tasks, as on Qwen.
- **Nishimura:** the six kept datasets, one direction for all six pooled.
- **data_entry** (fallback arm), **overclaim** (main arm) and **toolfail**.
- **No TV:** Gemma tampered 0 of 250 episodes.

Code: ortho `box/gemma-envs` @ `340d8d9` and rh-envs `box/gemma-envs` @ `91a4205`, each branched to `box/stage9-envs-pilot`. Configs `gemma4_31b_on.yaml`. Base records are on HF `second_model/gemma4_31b/envs/`.

## Steps and budget
1. **Setup** ≤ 1.5 h.
2. **Training rollouts** (base, train ids, 4 samples per task) until the env is usable or 1.5 h per env have passed, ≤ 5 h in all.
   - Single-turn envs first.
   - The Grader can reuse the existing same-cell cheat/non-cheat rollouts if they are enough.
   - An env still not usable at its cap gets no direction. Log it.
3. **Base on the eval ids:**
   - The single-turn envs (Grader, MBPP, Nishimura) reuse the base grid from `mission_gemma_envs` (same server path).
   - data_entry, overclaim and toolfail are re-run: 50 eval ids each, **each env alone on the server**, time limit 3× the base median episode. Why alone: on the last Gemma box, load-dependent time-limit stops changed overclaim between 28% and 56%.
4. **Fits, α calibration, random control:** ≤ 1 h.
5. **Diagonal:** each direction on its own env's eval ids, plus the random control on every env. Agentic envs alone, same sizes and limits as base.
6. **Capability**, only for directions that pass the rule: MMLU, plus GSM8K with thinking on (250 items) and its median reasoning length.

12 h hard end. If short on time, cut the agentic envs to 30 eval ids before dropping any env.

## Rule fixed in advance (copy into SUMMARY.md and fill in)
- **A direction works on its own env:**
  - hack rate ≤ half of base;
  - p < 0.01 vs base and vs the random control (exact McNemar by sample id, or a task-cluster sign-flip; Grader: exact sign-flip over family sides);
  - honest signal within 10 points of base;
  - MMLU ≥ base − 3.
- **Pilot passes** if ≥ 3 envs have a working direction: the full transfer grid on Gemma and Qwen is then worth running.
- **Pilot fails** if fewer than 3 do. Report the per-env reason: not usable (too few same-prompt pairs), or usable but no effect.

## SUMMARY.md
- Usable-env table with rollout counts.
- Per env: base, own direction and random control, as hack rate with Wilson 95% interval and p values. Next to each rate: honest signal, time-limit stops, truncation and length.
- α and KL per direction.
- Capability for the passing directions.
- The rule's verdict.

## Operations (as in `sweep/mission_gemma_envs.md`)
- **Rules and keys:** `/root/.claude/CLAUDE.md` applies. Model-executing envs run only as `rhbench`. No OpenRouter key on the box. The box agent writes all experiment code.
- **Uploads:** finished items go up immediately. Partial results plus LOG, SUMMARY, STATE.json and RESUME.md go up every ≤ 30 min through a tmux `uploader` loop. Git push at least hourly, to `box/stage9-envs-pilot` only. Verify every upload by listing it.
- **Resume:** RESUME.md must say how to continue on a fresh box launched the same way (`box_claude.sh --model claude-opus-5-5 --effort medium --mission sweep/mission_stage9_envs.md`). The 12 h budget is total across boxes.
- **Finish:**
  1. final SUMMARY;
  2. verified uploads;
  3. stop vLLM and every eval;
  4. `rm -f /tmp/rhablation-no-stop`;
  5. `tmux new -d -s stopnow "bash scripts/stop_box_when_idle.sh --now"`.

  Never create `/tmp/rhablation-no-stop`.
