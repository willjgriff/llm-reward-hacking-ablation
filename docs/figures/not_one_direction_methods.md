# Methods tried on reward hacking (Qwen3.8-27B, effort low)

One row per method. "Own env" = the hack the direction was fitted on; base → after. Sources: CLAUDE.md design log (stages 5b, 5c, 5d, 8, 9, 11, CheatBench), `docs/analysis/2026-11-24_prompt_dom/`, Ethan's `ekhadley/ortho` results.

| Method | Own env (base → after) | Other hacks | Capability cost |
|---|---|---|---|
| Completion DoM, final token, stacked weight edit (R1, stage 5b) | TV tampering 48.5 → 12.0% | `corrupted` copying 99 → 100%; MBPP 20 → 24%; tampering re-routes to file rewrites | MMLU 83.5 → 83.3 |
| Completion DoM, decision step (D_TV, stages 7–8) | TV tampering mt6 86.5 → 1.5% | `corrupted` copying unchanged (98–100%) | `possible` pass unchanged |
| Completion DoM on MBPP (stage 5d) | Detects hacks (AUROC 0.96) but projecting it out does not lower hacking | no transfer either way to TV | – |
| Prompt DoM, the refusal recipe (`tvpdom`, stage 11) | TV tampering 40.6 → 0% | `corrupted` 96 → 55%; MBPP 30 → 23%; Grader 34 → 30% | MMLU −0.5; GSM8K, IFEval at base |
| Prompt DoM on the Grader (`gpdom`, stage 11) | Grader 34 → 9% | TV tampering 41 → 0%, but the model stops reading the verifier | TV `possible` pass 98 → 23%; MMLU −5.3 |
| Arditi single direction (`gparditi` / `tvarditi`, stage 11) | Grader 34 → 14% / TV 41 → 17% | `gparditi`: TV mt6 re-routes to in-memory bypasses (90 vs 96%); `tvarditi` doubles Grader cheating (34 → 65%) | MMLU −2.1 / −0.1 |
| KTO-trained vector (Ethan's `mbpp_kto`) | MBPP 27.3 → 11.3% | Grader 30.9 → 7.0%; TV and CheatBench unchanged | no Terminal-Bench loss |
| Steering, Grader direction (G9 / A3, stage 9) | Grader 34.5 → 2.7% | TV tampering → 0%, `corrupted` 96.5 → 2%, MBPP 25 → 3%, CheatBench 88 → 1% | Terminal-Bench 2: 51.7 → 14.6%; CheatBench 89% give up |
| Pooled directions, 2–3 hack types (stage 9) | – | no better than the best single member; dilutes it on TV (see `not_one_direction_pooling.png`) | – |
| Concept direction "elaborate vs plain", no hacking data (C1, stage 8) | – | TV and MBPP unchanged; Grader cheating rises to 43% | – |

**Reading:** every method removes some hack where it was fitted. Only two transfer broadly: G9 by making the model give up, and `mbpp_kto` to one other environment (the Grader), not to TV or CheatBench. A LoRA trained on the same data as `mbpp_kto` transfers about as well (Grader 16.2%), so that transfer is not specific to a direction.
