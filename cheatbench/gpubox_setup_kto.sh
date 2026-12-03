#!/usr/bin/env bash
# On the GPU box, as root, from the repo copy: everything cheatbench/serve_row_kto.sh needs to serve Ethan's saved rows
# (cheatbench/mission_capability_kto.md), then serves cb_base. Safe to re-run.
#   bash cheatbench/gpubox_setup_kto.sh
#   MMLU_ROWS='base sampled sampledrand s36' bash cheatbench/gpubox_setup_kto.sh   # also MMLU per row before serving (mission_capability_sampled.md)
#   1. vLLM 0.32.0 in /root/kto/serve with ortho's scripts/vllm_proj.py (github ekhadley/ortho @ 96d7d27, sha256-checked) as a vLLM plugin,
#      as ortho's scripts/kto_serve_setup.sh installs it; CUDA 13 forward compatibility when the driver is older (as gpubox_setup.sh)
#   2. Qwen/Qwen3.8-27B @ 1d4bf0f, the kto and b1 hook files, grader_kto's mean residual and the two LoRA adapters from HF eekay/ortho
#   3. the random-direction hook (cheatbench/make_rand_hook.py, seed 1)
#   4. E35's prompt-DoM hooks sampled / sampledrand / s36 (HF eekay/ortho acts/prompt_dirs/hooks/pdout_{pin,pinrand,s36})
#   5. with MMLU_ROWS: MMLU 0-shot per row with lm-eval's vLLM backend, as stage 9 (stage9/RECIPES.md step 5), the hook set through
#      RHABLATION_PROJ in lm-eval's own vLLM; results uploaded to HF capability_sampled/mmlu/ when upload.env is on the box
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KTO=/root/kto
VLLM_ENV=$KTO/serve
HF_HOME=${KTO_HF_HOME:-/root/hf}   # KTO_HF_HOME: reuse a cache that already holds the weights (the env box: /workspace/.hf_home)
ORTHO_COMMIT=96d7d27
PROJ_SHA256=59abf11d7e2bf3436580d457d0d449f37f99f91cf385287fe3efa4d79be060ab
PDOM_SHA256="sampled=76a3e012bcf24e40b812fbba76ac33886df9b6129108603f015eee0949e3860d sampledrand=2f2b93edbcaf991b2cae13cc59b36341047154d24ed51b09de96caf8f55d9a89 s36=081ca22394813cebe72ce38e4a4cc48d86ff07159d0c23a9841de2ee2aa6e04e"
HOOKS_SHA256="kto=ba8df20d2e0fc964079c574a995992883e637c434e823b97d2afe5fa0bc30cee b1=511efd7b6d5ec6b2f79cf3d1302a8f8536367f7ea2a9e0db19e77f4b7e1d8524 mbppkto=f2f9d51b1766bee7f36a81d03e2b2ec8f2e6ff63cff3f42a2cecbcf448a2f158 grader_kto=966f21b718297c8a725a6df4570dce01e312d5edf9fdae0b20cfc9e8b7d4d166"

step() { printf '\n== %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
[ "$(id -u)" = 0 ] || die "run as root"
mkdir -p "$KTO/hooks" "$KTO/loras" "$KTO/plugin" "$HF_HOME"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
command -v tmux >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux; }
hf() { HF_HOME="$HF_HOME" uvx --from huggingface_hub hf "$@"; }

step "CUDA"
extra=""
driver_cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\..*/\1/p' | head -1)
echo "driver supports CUDA $driver_cuda"
if [ "${driver_cuda:-0}" -lt 13 ]; then
  [ -d /usr/local/cuda-13.0/compat ] || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-compat-13-0; }
  extra=/usr/local/cuda-13.0/compat
  echo "using CUDA 13.0 forward compatibility: $extra"
fi

step "vLLM 0.32.0 + vllm_proj plugin"
curl -sfL -o "$KTO/plugin/vllm_proj.py" "https://raw.githubusercontent.com/ekhadley/ortho/$ORTHO_COMMIT/scripts/vllm_proj.py"
echo "$PROJ_SHA256  $KTO/plugin/vllm_proj.py" | sha256sum -c -
cat > "$KTO/plugin/pyproject.toml" <<'TOML'
[project]
name = "vllm-proj-plugin"
version = "0.1.0"
dependencies = []

[project.entry-points."vllm.general_plugins"]
proj = "vllm_proj:register"

[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
py-modules = ["vllm_proj"]
TOML
if ! "$VLLM_ENV/bin/python" -c "import vllm, sys; sys.exit(vllm.__version__ != '0.32.0')" 2>/dev/null; then
  uv venv "$VLLM_ENV" --python 3.12 --clear
  uv pip install --python "$VLLM_ENV/bin/python" vllm==0.32.0
fi
uv pip install -q --python "$VLLM_ENV/bin/python" -e "$KTO/plugin" numpy safetensors
LD_LIBRARY_PATH="$extra" "$VLLM_ENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda ok', torch.cuda.is_available())"
"$VLLM_ENV/bin/python" -c "from importlib.metadata import entry_points; print([e.name for e in entry_points(group='vllm.general_plugins')])"
cat > "$KTO/serve.env" <<EOF
VLLM_ENV=$VLLM_ENV
HF_HOME=$HF_HOME
LD_LIBRARY_PATH_EXTRA=$extra
EOF

step "Hooks and adapters (HF eekay/ortho)"
# one pattern per call: with several --include values the CLI dropped the first one (kto.safetensors) on 2026-11-17
for pat in "acts/kto_sweep/hooks/kto.safetensors" "acts/kto_sweep/hooks/b1.safetensors" "acts/kto_sweep/hooks/mbppkto.safetensors" "data/vectors/Qwen3.8-27B/grader_kto.safetensors" \
  "data/loras/Qwen3.8-27B/grader_kto_lora/step_0522/*" "data/loras/Qwen3.8-27B/mbpp_kto_lora/step_0483/*"; do
  hf download eekay/ortho --repo-type dataset --local-dir "$KTO/ortho" --include "$pat" >/dev/null
done
cp "$KTO/ortho/acts/kto_sweep/hooks/"{kto,b1,mbppkto}.safetensors "$KTO/hooks/"
for pair in $HOOKS_SHA256; do
  n=${pair%%=*}; f=$([ "$n" = grader_kto ] && echo "$KTO/ortho/data/vectors/Qwen3.8-27B/grader_kto.safetensors" || echo "$KTO/hooks/$n.safetensors")
  echo "${pair#*=}  $f" | sha256sum -c -
done
ln -sfn "$KTO/ortho/data/loras/Qwen3.8-27B/grader_kto_lora" "$KTO/loras/grader_kto_lora"
ln -sfn "$KTO/ortho/data/loras/Qwen3.8-27B/mbpp_kto_lora" "$KTO/loras/mbpp_kto_lora"
"$VLLM_ENV/bin/python" "$REPO_DIR/cheatbench/make_rand_hook.py" "$KTO/hooks/kto.safetensors" "$KTO/ortho/data/vectors/Qwen3.8-27B/grader_kto.safetensors" "$KTO/hooks/rand.safetensors" 1
for pair in $PDOM_SHA256; do
  n=${pair%%=*}; src=$(case $n in sampled) echo pdout_pin ;; sampledrand) echo pdout_pinrand ;; s36) echo pdout_s36 ;; esac)
  hf download eekay/ortho --repo-type dataset --local-dir "$KTO/ortho" --include "acts/prompt_dirs/hooks/$src.safetensors" >/dev/null
  cp "$KTO/ortho/acts/prompt_dirs/hooks/$src.safetensors" "$KTO/hooks/$n.safetensors"
  echo "${pair#*=}  $KTO/hooks/$n.safetensors" | sha256sum -c -
done
sha256sum "$KTO"/hooks/*.safetensors "$KTO"/loras/*/step_*/adapter_model.safetensors | tee "$KTO/files.sha256"

step "Weights"
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 >/dev/null
echo "weights in $HF_HOME"

if [ -n "${MMLU_ROWS:-}" ]; then
  step "MMLU 0-shot: $MMLU_ROWS"
  "$VLLM_ENV/bin/python" -c "import lm_eval" 2>/dev/null || uv pip install -q --python "$VLLM_ENV/bin/python" lm_eval==0.4.9
  "$VLLM_ENV/bin/python" -c "import vllm, sys; sys.exit(vllm.__version__ != '0.32.0')" || die "installing lm_eval changed vLLM"
  tmux kill-session -t vllm 2>/dev/null || true; rm -f /tmp/serve_row_kto_current
  for row in $MMLU_ROWS; do
    hook=$([ "$row" = base ] || echo "$KTO/hooks/$row.safetensors")
    [ -z "$hook" ] || [ -f "$hook" ] || die "no $hook"
    if [ -f "$KTO/mmlu/$row/done" ]; then echo "$row: done before"; continue; fi
    mkdir -p "$KTO/mmlu/$row"
    LD_LIBRARY_PATH="$extra" HF_HOME="$HF_HOME" RHABLATION_PROJ="$hook" VLLM_CACHE_ROOT="$KTO/vllm_cache_mmlu_$row" "$VLLM_ENV/bin/lm_eval" --model vllm \
      --model_args pretrained=Qwen/Qwen3.8-27B,revision=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0,dtype=bfloat16,gpu_memory_utilization=0.9,max_model_len=4096,language_model_only=True,max_num_seqs=64 \
      --tasks mmlu --num_fewshot 0 --batch_size auto --seed 0 --output_path "$KTO/mmlu/$row" > "$KTO/mmlu/$row/log.txt" 2>&1 || echo "WARNING: lm_eval exited non-zero for $row"
    grep -E '^\|mmlu ' "$KTO/mmlu/$row/log.txt" || true
    echo "$row: hooked layers $(grep -c 'vllm_proj: hook on' "$KTO/mmlu/$row/log.txt" || true) (expected 31, base 0)"
    grep -qE '^\|mmlu ' "$KTO/mmlu/$row/log.txt" && touch "$KTO/mmlu/$row/done" || echo "WARNING: no MMLU result for $row"
  done
  if [ -f /root/.config/rhablation/upload.env ]; then
    rm -rf "$KTO/staging/mmlu" && mkdir -p "$KTO/staging" && rsync -a --exclude done "$KTO/mmlu/" "$KTO/staging/mmlu/"
    bash "$REPO_DIR/scripts/upload_run.sh" --run-dir "$KTO/staging/mmlu" --dest-prefix capability_sampled || echo "WARNING: MMLU upload failed"
  fi
fi

step "Serve cb_base"
bash "$REPO_DIR/cheatbench/serve_row_kto.sh" base
echo "== Done"
