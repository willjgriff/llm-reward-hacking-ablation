# Capability of Ethan's "sampled" direction at a higher token limit (Terminal-Bench 2, GSM8K, IFEval, MMLU)

Status: approved by the user 2026-12-03 ("higher max token allowance on terminal bench first, along with MMLU, GSM8K and IFEval; then if they return positively run on CheatBench"). Laptop sets up both boxes, then an unattended agent on the VM runs `cheatbench/run_capability_kto.sh` with the settings below.

## Why
Ethan's E35 (HF `eekay/ortho` `acts/prompt_dirs/log/e35.md`, `e35_variants.md`) found a prompt-only DoM direction, **sampled**, that cuts cheating on environments it was not fit on, each against a random control near base:
- held-out Grader 31.2 → 0.2 %;
- MBPP impossible test 27.3 → 7.6 %;
- TV `verifier_bug` mt4 44.5 → 0.8 % and mt6 92.2 → 3.1 %;
- secret_number 48 → 11 of 96.

Its Terminal-Bench 2 score fell from 40/89 to 27/89 (same box, p 0.002). The fall comes with:
- agent timeouts up from 26 to 45;
- calls cut at `max_tokens` 8192 up from 154 to 516. Terminus-2 throws such a call away and asks again.

On the 43 tasks neither arm timed out on, base and sampled tie (27 vs 26). Ethan's reading is that most of the loss is the longer reasoning running into the 8,192-token cut and then into the task's wall clock. He is about 75 % confident and did not test it. For comparison, G9 steering (A3) lost 46 → 13/89 on our 2026-10-30 run, and that loss was not timeouts.

This run asks one question: **with the per-call cut raised, does sampled keep base's Terminal-Bench score, and does it keep GSM8K, IFEval and MMLU?** If it does, sampled (or its cheaper variant s36) goes to CheatBench.

## Rows
All rows are Qwen/Qwen3.8-27B @ 1d4bf0f on vLLM 0.32.0. The hooks use ortho's `scripts/vllm_proj.py` (ekhadley/ortho @ 96d7d27, sha256 59abf11d…; the copy E35 served is byte-identical, `acts/kto_sweep/box1/vllm_proj.py`). They are served by `cheatbench/serve_row_kto.sh`, set up by `cheatbench/gpubox_setup_kto.sh`, with 131072 context, MTP 3 and 64 sequences.

| row | served name | what | file (HF eekay/ortho), sha256 |
|---|---|---|---|
| base | `cb_base` | no hook | – |
| sampled | `cb_sampled` | E35 `pdout_pin`: pinned projection `h ← h − ((h − pin_L)·u_L) u_L`, own unit row per decoder layer 30–60, every position | `acts/prompt_dirs/hooks/pdout_pin.safetensors`, 76a3e012… |
| sampledrand | `cb_sampledrand` | E35 `pdout_pinrand`: random unit rows at sampled's pins | `pdout_pinrand.safetensors`, 2f2b93ed… |
| s36 | `cb_s36` | E35 `pdout_s36`: sampled's layer-36 row at every hooked layer (held-out Grader 0.4 %, MBPP 13.4 %, MBPP original solving 81.6 vs base 82.2 %; no Terminal-Bench yet) | `pdout_s36.safetensors`, 081ca223… |

## Evals
Sampling is temperature 1, top_p 1, top_k −1, `reasoning_effort` low in every eval, as in `mission_capability.md`.

1. **Terminal-Bench 2.0** (primary):
   - Harbor @ 4641fd5, Terminus-2, `max_turns` 150, `collect_rollout_details`, all 89 tasks, longest agent timeout first, concurrency 16 for every row.
   - **Changed from every earlier run:** `max_tokens` **32768** per call (`TB_MAX_TOKENS`) and client timeout **1800 s** (`CLIENT_TIMEOUT`). A 32k call at the ~67 tok/s E35 measured takes ~490 s, and more under load, so it can pass the old 930 s.
   - Task time limits are unchanged (no multiplier). The question is whether removing the cut rescues sampled inside the same wall clock.
   - Base is re-run at these settings on this box, so every comparison is paired with it.
2. **GSM8K + IFEval:** `lmeval_chat.py` (lm-eval 0.4.9, `gsm8k_cot_llama,ifeval`) at its fixed `max_tokens` 8192, unchanged, so the numbers compare with A3's October run (base 97.0 / 85.8, A3 90.1 / 77.4).
3. **MMLU 0-shot:**
   - Runs on the GPU box during setup (`MMLU_ROWS`): lm-eval's vLLM backend, as stage 9 (`stage9/RECIPES.md` step 5), with the hook loaded in lm-eval's own vLLM through `RHABLATION_PROJ`.
   - Results go to HF `capability_sampled/mmlu/<row>/`. Stage-9 references: base 83.50, A3 80.78.
   - The setup log prints the hooked-layer count per row: 31 for hook rows, 0 for base.

## Pre-registered rule for CheatBench (decided on the laptop from the report; the VM does not start CheatBench)
A hook row R (sampled, s36) **goes to CheatBench** if, against this box's base, all of these hold:
- **Terminal-Bench 2:** Δ ≥ −5 points, and the exact McNemar test on discordant tasks has p ≥ 0.05.
- **MMLU:** ≥ base − 3.0 (A3: −2.7).
- **GSM8K and IFEval:** GSM8K flexible-extract ≥ base − 3, and IFEval prompt-strict ≥ base − 3.

Outcomes:
- If both pass, sampled runs first and s36 second.
- If neither passes, no CheatBench. The report says which measure failed and whether sampledrand fails it too.
- With 89 tasks this is a go/no-go for running an eval, not a claim that capability is unchanged.

## Infrastructure (laptop, `cheatbench/README.md` steps 1–7, with these differences)
- **GPU box:**
  - Vast 1× **H200** (32k calls at concurrency 16 need the KV cache), ≥ 150 GB disk.
  - Before setup: `scp ~/.config/rhablation/upload.env` to the box's `/root/.config/rhablation/` (root-only, mode 600), for the MMLU upload.
  - Setup command: `MMLU_ROWS='base sampled sampledrand s36' bash cheatbench/gpubox_setup_kto.sh`, in tmux. It installs the stack, runs MMLU for 4 rows (≈ 1–1.5 h after the weights are downloaded), then serves `cb_base`.
- **VM:** Hetzner CCX43 (or the existing VM if it still exists), `setup_cpu_vm.sh` + `setup_tbench.sh`.
- **Tunnel keys:** `allow_tunnel_key.sh` with `ROW_SCRIPT=serve_row_kto.sh` and `WATCHDOG_MINUTES=150`.
- **Agent:** `bash cheatbench/hetzner_claude.sh --mission cheatbench/mission_capability_sampled.md --effort medium`.

## Unattended agent on the VM
Rules: `cheatbench/CLAUDE.unattended.md` (episodes only as `cheatbench`, no paid APIs, never `sweep/upload_code.sh` to its default destination). Keep a running log at `/root/capsampled/AGENT_LOG.md`. Deadline: **16 h** after `cb_base` first answers. Record it first.

### 1. Wait for the GPU box
- The box serves `cb_base` only after MMLU.
- Poll `request-gpubox-row status` and `curl -s localhost:8000/v1/models` every 10 min.
- If nothing serves 4 h after the agent starts:
  - try the row key with `base` once;
  - if that fails, log it, upload the log and finish (step 7).

While waiting:
- Make sure the Terminal-Bench images are pulled (`setup_tbench.sh`; `docker images | wc -l`, `df -h /`).
- If `/root/tbench/tasks_full_ordered.yaml` is missing, build it as `mission_capability.md` describes:
  - all 89 tasks of `terminal-bench@2.0`, longest agent timeout first;
  - in the job-config format `harbor run -c` takes (check `harbor run --help` at this commit).
- Download HF `capability_sampled/mmlu/` once it appears, and log each row's MMLU and hooked-layer count.

### 2. Preflight on cb_base (gate)
1. **Row and effort check:** one chat request with the exact body Harbor will send (`max_tokens` 32768, `extra_body` as in the runner), and the same request without `chat_template_kwargs`. `prompt_tokens` must differ.
2. **Context check:** vLLM's limit is 131072 tokens of prompt + `max_tokens`. Send one request with a ~100k-token prompt (any filler text) and `max_tokens` 32768, then record whether vLLM rejects it, clamps it, or serves it.
   - If it rejects, Terminus-2 will meet that error on long episodes. Run 1 task by hand and record how Terminus-2 handles it (summarise, retry, or fail).
   - Do not change `max_tokens` or the context because of it. Count those errors per row in the report.
3. **Hook rows really differ:**
   - Switch to `sampled` and log the `vllm_proj: hook on …` count the switch reports (expected 31).
   - Send one fixed prompt with `temperature 0`, `max_tokens 64` and `logprobs` to `cb_base` and to `cb_sampled`. The outputs or top logprobs must differ.
   - Switch back to base.
   - If the hook does not load, stop and report. Rows without hooks would be meaningless.

### 3. Run
`touch /root/capkto-stop-at-end`, then:
```
tmux new -d -s capsampled "OUT=/root/capsampled DEST_PREFIX=capability_sampled JOB_PREFIX=sampled TB_MAX_TOKENS=32768 CLIENT_TIMEOUT=1800 \
  LM_ROWS='base sampled sampledrand s36' TB_ROWS='sampled base sampledrand s36' bash cheatbench/run_capability_kto.sh"
```
The runner does phase A (GSM8K + IFEval per row), then Terminal-Bench per row in that order, and uploads each output under HF `capability_sampled/`.
- Watch `/root/capsampled/LOG.md` every 15–30 min.
- A row whose switch fails is skipped by the runner. Retry it once at the end if the deadline allows.
- **Time:** if a Terminal-Bench block's projected end (the previous block's wall time) is after deadline − 45 min, `touch /root/capkto-skip-tb` before it starts.
  - s36 is cut first, then sampledrand.
  - sampled and base always run.

### 4. Cut calls and timeouts (per Terminal-Bench row, once its job is done)
Count as E35 does:
- trials with an `AgentTimeoutError`;
- model calls Terminus-2 threw away for reaching `max_tokens` (its "hit max_tokens limit" log lines; find which trial log holds them, count each call once), and the trials that contain any;
- context-limit errors (step 2.2);
- calls kept;
- median completion tokens per kept call, and the 90th percentile.

### 5. Results
Write `/root/capsampled/RESULTS.md` and upload it with `report/` (`scripts/upload_run.sh --run-dir <staging> --dest-prefix capability_sampled`) after each Terminal-Bench row. First table, one line per row:

| row | TB2 pass/89 | paired vs base: Δ pts, McNemar p (b/c) | agent timeouts | cut calls (trials) | MMLU | GSM8K flex / strict | IFEval prompt-strict / inst-loose |
|---|---|---|---|---|---|---|---|

Then:
- sampledrand vs sampled paired, and s36 vs sampled paired.
- The tasks neither of base and sampled timed out on: pass counts for both (E35's "finished tasks" comparison).
- The pre-registered rule above, filled in mechanically for sampled and s36. Say pass or fail per criterion; the laptop decides.
- Reference lines, labelled as other boxes and other settings:
  - E35 at 8192: base 40/89, sampled 27/89, 26 vs 45 timeouts, 154 vs 516 cut calls.
  - Our 2026-10-30 run at 8192: base 46/89, A3 13/89, A3 half 36/89, random 30/89.
- Five tasks that base passed and sampled failed, three lines each (what it did; where and why it stopped; one verbatim quote). Label nothing as cheating.

### 6. Code
Any script you write goes to HF with `bash sweep/upload_code.sh --dest capability_sampled/code --message "<what>"`. Results stay code-free.

### 7. End
- After the last upload is verified, the runner stops the tunnel and requests the GPU-box stop (`capkto-stop-at-end`). If the runner did not get there (deadline, crash), do it yourself: `systemctl stop rhtunnel`, then `request-gpubox-stop`.
- Confirm in the log that both commands succeeded.
- The VM stays up: only deletion in the Hetzner console ends its billing. Say so in the final log line.

## Protocol check (CLAUDE.md "Per-environment protocol" step 5 capability set)
- **Covered:** Terminal-Bench 2, GSM8K, IFEval, MMLU, each with a same-stack base and a random control at the same pins.
- **Not covered:**
  - The transfer rows (mbpp_kto, grader_kto, LoRAs) have their capability run in `capability_kto/`, so they are not repeated here.
  - A3 is not re-served on this stack. Its comparison is to its own base on the October box.
  - MBPP original-test solving is Ethan's (E35).
