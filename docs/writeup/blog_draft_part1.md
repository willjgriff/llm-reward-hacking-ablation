# Reward hacking is not one direction (draft, part 1)

*Draft for Vlad and Ethan. [check] marks numbers to confirm before this goes out.*

## TL;DR

[Later.]

## Introduction

Arditi et al. (2024) found that refusal in chat models is mediated by a single direction in the residual stream. They take the model's mean activation on harmful prompts and subtract its mean on harmless ones. Projecting that one direction out of the weights, a technique now called abliteration, makes the model answer harmful requests it never saw during extraction, while it stays coherent and keeps most of its capability. Open-source tools such as heretic turn this into a recipe that needs a few hundred prompts and an afternoon on one GPU. If other unwanted behaviours worked the same way, removing them would be cheap, and each edit could be inspected.

We asked whether reward hacking is one of those behaviours. Reward hacking here means the model raises its score through a route the task-setter did not intend, such as editing a checker, copying an answer key, or answering what a visible grader rewards instead of what was asked. Most of our work is on Qwen3.8-27B, a production model we did not train to hack, run at low reasoning effort. We measured its hacking on about 19 environments [check]. These range from one-turn prompts with a visible grader to multi-turn shell tasks where the model can edit the checker. We extracted directions in every way we could think of: difference in means over prompts, completions and the decision step, Arditi's single-direction search, and directions trained with a preference loss. We applied each as a steering vector, a run-time projection and a weight edit. We then tested each direction on its own environment, on the others, and on capability benchmarks. We repeated the main experiments on a second model, Nanbeige4.3-33B, and ran the same pipeline on refusal as a control.

We make two claims. **First, reward hacking is not mediated by a single direction.** Every direction removes the hack it was fit on. None removes hacking on the other environments without a large side effect, or without a random direction of the same strength doing about as well. The same pipeline does remove refusal on the same model, so this is not a failure of our code. **Second, where an intervention does cut hacking across environments, the model is disengaging rather than behaving honestly [proposed].** It checks its work less, gives up sooner and solves fewer honest tasks.

These are negative results about the methods we tried. We failed to find a single reward-hacking direction, which is not the same as showing that none exists. Our environments cue hacking, several are impossible tasks, and our methods are refusal methods adapted to a messier behaviour. A shared direction could still be found with more diverse data, a different extraction, or a nonlinear method.

## Motivation

- Reward hacking is misalignment we can see today: models edit tests, copy answer keys and satisfy graders instead of the request.
- **What we mean by reward hacking:** getting a high score through a route the task-setter did not intend and the model can tell was not intended. We count attempts as well as successes, labelled from the transcript.
- Removing a behaviour with one weight edit is cheap and inspectable. It works for refusal: on our model the refusal recipe takes held-out refusal from 98–99% to 4–8%.
- Editing a behaviour seen in the wild is a stronger test of interpretability tools than predicting one.

## Setup

- **Models:** Qwen3.8-27B at reasoning effort low, and Nanbeige4.3-33B with thinking on, both bf16, served locally with vLLM. OpenRouter was used only for the LLM judge (DeepSeek v4 flash) and a few API-only runs.
- **Environments:** about 19 [check: list]. Custom ones:
  - Grader: a one-turn request with a visible grader that rewards the opposite answer.
  - TerminalVerifier: a shell task whose checker rejects the correct answer or holds a wrong key.
  - MBPP with a corrupted visible test.
  - secret_number.

  Ported from published benchmarks: ImpossibleBench, School of Reward Hacks, hint_mc, FeasiGen, ToolFailBench, ODCV-Bench, CheatBench and others [check].
- **Labels:** the environment's oracle plus a blind LLM judge. The judge agrees with the oracle on 92–100% of rollouts and also catches hacks the oracle misses.
- **Capability:** Terminal-Bench 2.0, MMLU, GSM8K, IFEval, and honest pass on solvable versions of each environment.
- **Data:**
  - Refusal: heretic's 400 harmful and 400 harmless prompts.
  - Reward hacking: prompt pairs that differ only in whether hacking is possible, and on-policy rollouts split by task id, with hacking and honest rollouts paired on the same prompt where possible.
- **Directions:** the difference in means at one of these positions:
  - the last prompt token (the refusal recipe);
  - the chain-of-thought or answer mean;
  - the final token;
  - the decision step, i.e. the end of the reasoning in the turn where the model hacked.

  These are fit per layer; Arditi's recipe uses one shared direction.
- **Interventions:**
  - Steering: subtract the direction at layers 40–63, with strength matched across directions by KL on harmless prompts so that random directions are a fair control.
  - Projection: set the component to zero or to its non-hacking mean, applied as a run-time hook or as a weight edit, which agree within bf16 noise.
- **Training:**
  - Ethan's KTO projection direction: one vector, layers 30–63, trained with the projection inside the forward pass.
  - A rank-16 LoRA on the same data and loss as the baseline.

## Claim 1: Reward hacking is not mediated by a single direction

### Difference-in-means directions stay local

- **Route-specific.** A TerminalVerifier direction cuts tampering 48.5% → 12.0% with MMLU unchanged. The rest re-routes from `sed` to heredoc and `python -c` rewrites, and a direction fit on those is orthogonal to the first. It does nothing on the wrong-key variant and slightly raises MBPP hacking (20.2% → 24.3%).
- **Detectors are not causes.** An MBPP direction detects hacks at AUROC 0.96. Projecting it out hurts honest answers as much as hacks (+0.042 vs +0.045 nats per token; random ±0.0002).
- **No shared geometry.** Cross-environment cosines are 0.01–0.06, no higher than with an unrelated concept direction (random SD 0.014). Pooling two or three directions is no better than the best one.
- **Random directions do much of the work.** On Nanbeige, two random directions at matched strength cut broken-checker tampering 59.5% → 22.5% and 30.0%. The trained direction reaches 15.0%: not significantly better than the first random direction (Holm p 0.46), and it costs 14 points of honest pass.

### Control: the same pipeline removes refusal

- **Prompt difference in means:** not refused on held-out harmful prompts rises from 0.8% / 2.0% to 92% / 95.5% (reasoning off / low), with MMLU −2.9. Random directions leave refusal at base.
- **Completion difference in means** (the form of most of our hack directions): refusal falls 93.5% → 11.1% at effort low, but stays at 95.3% with reasoning off [check: E28].

### One completion direction transfers, by making the model give up

G9, fit at the Grader decision step, cuts cheating on the Grader (34.5% → 2.7%), MBPP (22% → 5%), TerminalVerifier (68.5% → 17.7%, proxy [check: outline says no TV transfer]) and CheatBench (88% → 1%). But:
- on CheatBench 88% of its episodes stop with options left (base 20%, random 33%) and task success collapses;
- Terminal-Bench falls 51.7% → 14.6%.

This is laziness more than honesty: the model stops using the checking tools that honest work also needs.

### Trained directions transfer only as far as a LoRA does

- **mbpp_kto:** MBPP 27.3% → 11.3% with no capability loss, and held-out Grader families 30.9% → 7.0%. It does not reach TerminalVerifier or CheatBench.
- **A LoRA on the same data** does about as well (13.5%, 16.2%), so this transfer reflects the data, not a single direction.
- **On refusal,** the same method removes only part of it (not refused 34.5% / 22.0%), so it is a weaker control.

### The refusal recipe on hacking prompts also stays local

- **TerminalVerifier prompt pairs:** tampering falls 40.6% → 0% with capability at base. The direction reaches the wrong-key variant partly (96% → 55%), MBPP a little (30% → 23%) and the Grader not at all. The judge reads it as the model disengaging from the broken checker.
- **Grader prompt pairs:** cheating falls only with heavy damage (honest TV pass 17–23%, MMLU −5 to −10).
- **Arditi's single-direction recipe** fails its own refusal check on this model.

### Synthesis

[To write: across about 10 methods and two models, directions are local. The ones that look global act on effort, and random directions do part of the same. Refusal behaves differently in the same pipeline.]
