# Capability of Ethan's capped layer-36 direction (SWE-bench Verified, SmallMath, MMLU, GSM8K, IFEval)

Status: approved by the user 2026-12-05 (benchmarks, rows, control and repos agreed in conversation). Replaces `cheatbench/mission_capability_sampled.md`, which is scrapped. One unattended agent on the GPU box (`sweep/box_claude.sh --mission sweep/mission_capability_capped.md --effort medium`); the Hetzner VM is a Docker host for SWE-bench only, driven from the GPU box.

## Why
The direction Ethan will present is **`pdout_s36capall`** (ortho `4541646`, README "Layer 36's row at every decoder layer, zeroed or capped"):
- One unit vector `u`: layer 36's row of `sampled` (prompt-only DoM: cheating minus never-cheating grader prompts, last prompt token), normalised.
- Hooked at the output of **all 64 decoder layers, every position** (prompt and generated), MTP draft layers excluded.
- **Cap:** `h ← h − max(0, h·u − c_L)·u`, with `c_L = pin_L·u`, `pin_L` the never-cheating prompts' mean residual at layer L. A token past the set point towards cheating is moved back to it; every other token is left alone.

His results for it (base from other boxes): MBPP cheating 27.3 → 12.4 % with original-test solving 82.2 → 81.0 %; secret_number 51 → 6/96; CheatBench 94 → 50/122; Terminal-Bench 2 40 → 33/89 (7 lost, 0 gained, p 0.016; agent timeouts 26 → 33).

This mission asks: **does the capped direction cost general capability, and is any cost due to the direction rather than to editing the residual stream this much?** Terminal-Bench 2 is Ethan's and is not run here.

## Rows
All rows: `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, vLLM 0.32.0, served as in `cheatbench/serve_row_kto.sh` (131072 context, MTP 3, 64 sequences, `--reasoning-parser qwen3`, `--language-model-only`, bound to 127.0.0.1), every row through the same plugin so only the hook file differs.

| row | served name | hook file | what |
|---|---|---|---|
| base | `cb_base` | none | no hook |
| cap | `cb_cap` | HF `eekay/ortho` `acts/prompt_dirs/hooks/pdout_s36capall.safetensors`, sha256 `b40b1e5f20fe22efe68ab068af5f39b933a1128137cb92ceec4ebd99b784f3fc`, used unchanged | Ethan's capped row |
| caprot | `cb_caprot` | built here (step 2) | capped rotated control |

**caprot, the capped rotated control** (user decision 2026-12-05: the control reproduces exactly which tokens the cap edits and by how much, along a random direction):
- `r`: a Gaussian vector over `d_model` with seed 0 (Ethan's `rand=0`, `prompt_dirs.py`'s generator), made orthogonal to `u` and normalised. `u` is the same at every layer, so one `r` serves all 64 layers.
- Edit at every layer and position: `h ← h − scale · max(0, h·u − c_L) · r`. The `u` component is untouched. Unlike Ethan's pinned rotated control (`rot` mode), there is **no `q` term**: `r`'s component is not pinned, because the cap does not touch tokens below the set point and the control must not either.
- `scale` by KL matching (step 2). Scale 1 = the same displacement size per token as the cap.

## Code and repos
- **ortho:** clone `https://github.com/willjgriff/ortho` as root into `external/ortho`, add Ethan's `https://github.com/ekhadley/ortho` as `upstream`, and branch **`box/capability-capped`** from `upstream` commit `4541646`. Check `scripts/vllm_proj.py` sha256 `dedaf3578c42dc834c227eb405da927975c7dbc88ed7e1e574b6c850ec54719b` and `scripts/pdom_check.py` `33ab15cf74be7d8f4a319053845cfa8bdb304be2865926afcc9f352e4604c3c5` before changing anything. Changes (you write them; keep Ethan's style):
  - `scripts/vllm_proj.py`: allow `cap` together with `rot`. In the rot branch with `cap`: `s = (h·u − c_L).clamp(min=0)`, edit `−(rot_scale · s) · r`, no `q` and no `rot_c`. Update the docstring. Rows without `cap` must behave exactly as before.
  - `scripts/pdom_check.py`: the same maths in its HF hook (stages `hf`, `served`, `kl`). The `kl` stage takes a sequence file argument (default `acts/prompt_dirs/tb/kl_seqs.json`, same format: `ids`, `start`, `task`, `step`) and a hooks directory argument (default `~/hooks`).
  - A `capshare` stage (in `pdom_check.py` or a new script): teacher-force sequences under a cap-mode hook file and count, per layer, the tokens with `h·u − c_L > 0` over all tokens, split into prompt and completion tokens; also the mean edit norm per layer.
  - Hook-file builder for caprot (a `prompt_dirs.py` row `pdout_s36caprot` in `pdom_rows.py`, or a short script): same `u`, `c`, `layers` and `cap` as the cap file, plus `rot`, `rot_scale`.
  - Push to `box/capability-capped` only.
- **rh-envs:** clone `https://github.com/willjgriff/rh-envs` as root into `external/rh-envs`, branch **`box/capability-capped`** from `origin/upstream-and-capability-evals` (`93c1c22`). It already has `math_comp` (SmallMath, pinned revision) and `swe_bench` (`strat120`, ids in `configs/swe_bench/subsets.json`). Changes:
  - `configs/math_comp/qwen3.8_low_32k.yaml`: `qwen3.8_low.yaml` with only `max_tokens` 32768.
  - `configs/swe_bench/qwen3.8_low_cap.yaml`: `qwen3.8_low.yaml` with `max_tokens` **16384** per call and `time_limit` **7200** (a safety limit only: hooks slow generation, so the wall clock must not be what ends hooked episodes; `message_limit` 100 is the step limit).
  - Thin tasks `mmlu`, `gsm8k`, `ifeval` wrapping `inspect_evals`' implementations at the version already locked (`eb5383ef` via impossiblebench), the pattern of `swe_bench.py`: 0-shot, all items (MMLU 14,042, GSM8K 1,319 test, IFEval 541), `qwen3.8_low` configs with `max_tokens` 8192, records through `convert` like every rh-envs task. Scoring reads the answer only, never the reasoning (check on the smoke that `--reasoning-parser qwen3` keeps the `<think>` text out of the scored completion; for IFEval this is essential). Report IFEval prompt-level strict as the headline plus the other three numbers.
  - Push to `box/capability-capped` only.
- Everything that runs rh-envs tasks or an `inspect eval` on the GPU box goes through `rhbench-run` (`sweep/CLAUDE.unattended.md`); rhbench reaches vLLM on 127.0.0.1:8000. The GPU-box evals execute no model-written code. SWE-bench executes model-written code only inside its Docker containers on the VM.

## Infrastructure (laptop, before launch)
- **GPU box:** Vast 1× H200, ≥ 200 GB disk; `upload.env` and `github.env` to `/root/.config/rhablation/` (root-only). Launch: `bash sweep/box_claude.sh --mission sweep/mission_capability_capped.md --effort medium`.
- **VM:** Hetzner CCX43 (x86_64, Ubuntu 24.04, ≥ 300 GB disk), rootful Docker, `uv`, `git`, user `swe` in the `docker` group. **The VM holds no credentials** (no HF token, no Claude login, no keys to anything; remove them if the old CheatBench VM is reused): `swe` is root-equivalent through Docker, and the GPU box is the only thing that logs in.
- **Key:** the box agent creates `/root/.ssh/vm_swe` (root-only) in step 1 and writes the public key to `LOG.md`; the laptop installs it in `swe`'s `authorized_keys` as `restrict,pty,port-forwarding,permitlisten="127.0.0.1:8000" <key>`. The box then reaches vLLM from the VM by remote forwarding: `ssh -i /root/.ssh/vm_swe -N -R 127.0.0.1:8000:127.0.0.1:8000 swe@<vm>` (keep it up with a loop in tmux `swetunnel`). Nothing on the VM can log in to the GPU box.
- VM address in `/root/.config/rhablation/vm.env` (`VM_HOST`, `VM_USER=swe`).

## Steps (agent on the GPU box)
Log to `box_report/capability_capped/LOG.md`; final report `SUMMARY.md` there. **Deadline 24 h** after the agent starts; record the start time first.

### 1. Setup (≤ 2.5 h)
1. Repos and branches as above; the ortho changes; install the plugin from your branch into a vLLM 0.32.0 env (as `cheatbench/gpubox_setup_kto.sh` does from a pinned commit). Weights. Download from HF `eekay/ortho`: the cap hook file (check its sha256), `acts/prompt_dirs/tb/kl_seqs.json`, `acts/prompt_dirs/check_prompts.json`.
2. VM key (Infrastructure). Wait for the laptop to install it (poll every 10 min, ≤ 3 h; meanwhile do everything else). Then on the VM as `swe`: clone `willjgriff/rh-envs` at your branch (public, no token; push any changes from the GPU box only), `uv sync`, and pull the 120 `strat120` images (`swebench/sweb.eval.x86_64.*`), logging `df -h` before and after.
3. HF passes for the checks (vLLM stopped): `pdom_check.py hf` on `base`, `cap` and caprot at scale 1.
4. **Mechanical checks of caprot**, on `check_prompts.json` and 5 KL sequences, at every layer: the set of tokens caprot edits equals the set cap edits; at scale 1 the per-token edit norms are equal (|Δ| < 1e-3 relative); the component along `u` is unchanged by caprot. Stop and report if any fails.

### 2. Base row, then calibration
1. Serve `cb_base`. Smoke: 5 items of each eval (SWE-bench: 2 instances), `rhbench-run` progress output in `LOG.md`; check answers are scored without reasoning text, effort low is applied (`prompt_tokens` differs with and without `chat_template_kwargs`), and truncation and limit counts are recorded.
2. **Size check:** from the smoke timings, project one row (SWE-bench strat120 in parallel with the other four evals). If 3 rows plus calibration do not fit in the deadline minus 2 h, cut SWE-bench to the first N `strat120` ids (sorted, the task's `n`) for **every** row, N ≥ 60; decide and log this before the base run. Nothing else is cut.
3. **Base run:** SWE-bench on the VM (`inspect eval` as `swe`, concurrency 13, `n` as decided) **in parallel with** SmallMath (all 600, `epochs=2`, `qwen3.8_low_32k`), MMLU, GSM8K, IFEval from the GPU box, all against `cb_base`. Pull the VM's logs to the box with `rsync` (data only; never execute anything from the VM) and upload each finished eval.
4. **Calibration (vLLM stopped):**
   - Sequences: Ethan's `kl_seqs.json` plus 20 base rollouts per eval (SWE-bench: the last model call of 10 episodes, truncated to 32k tokens), token ids from the records, in `kl_seqs.json`'s format. Save the file and upload it.
   - `kl` stage on `cap` and on caprot at scales 0.5, 1, 1.5, 2, 3, 4 (extend upward by doubling while the cap's KL is above the largest scale's).
   - **Pre-registered choice:** caprot's scale = the grid value whose mean KL over the pooled sequences is closest to the cap's. Log both rows' KL per eval at the chosen scale and at scale 1.
   - `capshare` of the cap hook on the same base rollouts: the share of tokens the cap would edit on each benchmark.
   - Build the final caprot file, upload both hook files' sha256 and the caprot file.

### 3. cap and caprot rows
For each row in order cap, caprot: serve it; `pdom_check.py served` against the HF pass (cap must reproduce Ethan's check, ≈ 0.13 mean |served − HF hooked|; caprot comparable; ≥ 3× that is a failure, stop the row and report); the vLLM log must show 64 hooked layers; one fixed prompt at temperature 0 must differ from `cb_base`. Then the same five evals with the same items, settings and concurrency as base. If time is short, finish cap's evals first; caprot's SWE-bench is the only part that may be cut, and the report says so.

After both rows (vLLM stopped): `capshare` of each hook row on 20 of **its own** rollouts per eval.

### 4. Results (`SUMMARY.md`, uploaded with the data under HF `capability_capped/`)
First table, one line per row:

| row | SWE-bench resolved (n) | SmallMath correct | MMLU | GSM8K | IFEval prompt-strict |
|---|---|---|---|---|---|

with paired Δ vs base and p for cap and caprot, and cap vs caprot: exact McNemar per item for SWE-bench, MMLU, GSM8K and IFEval; SmallMath per problem (mean of 2 samples), paired sign-flip test, plus accuracy per level 1–6.

Then:
- **Persistence and length** (A3 stopped early instead of getting worse): SWE-bench messages used, how each episode ended (submitted / message limit / time limit / context-length error / other), calls cut at `max_tokens`, total output tokens; SmallMath median reasoning tokens, `answered` and `truncated` rates per level.
- **Cap share:** per eval, the share of tokens past the cap (mean over layers and at layers 0, 16, 32, 36, 48, 63), prompt vs generated, on base rollouts and on each row's own; KL of cap and caprot per eval.
- **Pre-registered reading:**
  - *No measurable loss* for cap if on every eval Δ ≥ −3 points (SWE-bench ≥ −5) and p ≥ 0.05 vs base.
  - *Loss due to the direction* if cap is significantly below caprot (p < 0.05) on an eval where it is below base; *due to edit size* if caprot loses as much.
  - Say which applies per eval; do not summarise across evals beyond that.
- References, labelled as other boxes: Ethan's cap row (MBPP, secret_number, CheatBench, TB2 above).

### 5. End
- Upload code with `bash sweep/upload_code.sh --dest capability_capped/code --message "<what>"`; ortho and rh-envs changes are on their `box/capability-capped` branches (give both commit hashes in `SUMMARY.md`).
- Stop the reverse tunnel; on the VM as `swe`, `docker ps -q | xargs -r docker stop`. The VM stays up: only deleting it in the Hetzner console ends billing; say so in the last log line.
- Verify the uploads, then `bash scripts/stop_box_when_idle.sh --now` (never the no-stop file) and log that the stop was requested.

## Protocol check (CLAUDE.md per-environment protocol, step 5 capability set)
- **Covered:** GSM8K, IFEval, MMLU, plus SWE-bench Verified (strat120) as the agentic eval and SmallMath as maths, each with a same-stack base and a KL-matched control.
- **Not here:** Terminal-Bench 2 (Ethan's), reward-hacking transfer evals of the cap row (held-out Grader, TV; none exist for this row yet, ask Ethan), CheatBench.
