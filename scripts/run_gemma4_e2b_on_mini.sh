#!/usr/bin/env bash
# Issue #6 runner. Execute only on the Mac Mini, from any cwd.
set -euo pipefail

HOST="$(hostname)"
case "$HOST" in
  *Mac-Mini*|*mac-mini*|*macmini*) ;;
  *)
    echo "REFUSING: hostname '$HOST' is not the Mac Mini"
    exit 2
    ;;
esac

ROOT="/Users/harpaz/Code/DS_training_projects/arxiv-qlora-rag"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"

DATA_DIR="data/qlora_gemma4_e2b"
ADAPTER_DIR="models/gemma4_e2b_qlora_adapters"
FUSED_DIR="models/gemma4_e2b_qlora_fused"
MODELFILE="Modelfile.gemma4_e2b_qlora"
STATUS="$DATA_DIR/status.txt"
MLX_MODEL="mlx-community/gemma-4-e2b-it-4bit"
BASE_OLLAMA="gemma4:e2b-mlx"
FT_OLLAMA="gemma4-qlora:e2b"
PY=".venv/bin/python"
MLX_PY=".venv-qlora/bin/python"

mkdir -p "$DATA_DIR" "$ADAPTER_DIR"
say() { printf '%s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$*" | tee -a "$STATUS"; }

lines() { wc -l < "$1" | tr -d ' '; }

say "start host=$HOST"

pull_attempt=0
until ollama list | awk 'NR>1 {print $1}' | grep -qx "$BASE_OLLAMA"; do
  pull_attempt=$((pull_attempt + 1))
  if [[ "$pull_attempt" -gt 12 ]]; then
    say "FAILED: ollama pull $BASE_OLLAMA stalled 12 times"
    exit 1
  fi
  say "pull attempt $pull_attempt for $BASE_OLLAMA"
  if ollama pull "$BASE_OLLAMA"; then
    say "pull command returned success"
  else
    say "pull attempt $pull_attempt stalled; retrying in 20s"
    sleep 20
  fi
done
say "ollama model present: $BASE_OLLAMA"

if [[ ! -f "$DATA_DIR/train.jsonl" ]]; then
  cp data/qlora/train.jsonl data/qlora/valid.jsonl "$DATA_DIR/"
fi

"$PY" - <<'PY'
from pathlib import Path
import yaml
out = Path("data/qlora_gemma4_e2b/lora_config.yaml")
if out.exists():
    raise SystemExit(0)
config = {
    "model": "mlx-community/gemma-4-e2b-it-4bit",
    "train": True,
    "fine_tune_type": "lora",
    "data": "data/qlora_gemma4_e2b",
    "seed": 42,
    "num_layers": 35,
    "batch_size": 4,
    "iters": 600,
    "val_batches": 25,
    "learning_rate": 0.0001,
    "steps_per_report": 10,
    "steps_per_eval": 50,
    "save_every": 200,
    "adapter_path": "models/gemma4_e2b_qlora_adapters",
    "max_seq_length": 2048,
    "grad_checkpoint": True,
    "mask_prompt": True,
    "lora_parameters": {"rank": 16, "scale": 2.0, "dropout": 0.05},
    "lr_schedule": {
        "name": "cosine_decay",
        "warmup": 40,
        "arguments": [0.0001, 600, 1.0e-05],
    },
}
out.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY

if [[ ! -f eval/outputs_zero_shot_gemma4_e2b.jsonl || "$(lines eval/outputs_zero_shot_gemma4_e2b.jsonl)" -ne 60 ]]; then
  say "baseline generation"
  "$PY" main.py baselines \
    --model "$BASE_OLLAMA" \
    --zs-out eval/outputs_zero_shot_gemma4_e2b.jsonl \
    --rag-out eval/outputs_rag_gemma4_e2b.jsonl
fi
test "$(lines eval/outputs_zero_shot_gemma4_e2b.jsonl)" -eq 60
test "$(lines eval/outputs_rag_gemma4_e2b.jsonl)" -eq 60
say "baseline outputs ready"

if [[ ! -f eval/judge_scores_gemma4_e2b_qwen35_9b.jsonl || "$(lines eval/judge_scores_gemma4_e2b_qwen35_9b.jsonl)" -ne 120 ]]; then
  say "baseline judge qwen3.5:9b"
  "$PY" main.py judge \
    --model qwen3.5:9b \
    --zs-path eval/outputs_zero_shot_gemma4_e2b.jsonl \
    --rag-path eval/outputs_rag_gemma4_e2b.jsonl \
    --out-path eval/judge_scores_gemma4_e2b_qwen35_9b.jsonl
fi
test "$(lines eval/judge_scores_gemma4_e2b_qwen35_9b.jsonl)" -eq 120
say "baseline judge ready"

if [[ ! -f eval/results_summary_gemma4_e2b_qwen35_9b.md ]]; then
  "$PY" main.py metrics \
    --judge-path eval/judge_scores_gemma4_e2b_qwen35_9b.jsonl \
    --zs-path eval/outputs_zero_shot_gemma4_e2b.jsonl \
    --rag-path eval/outputs_rag_gemma4_e2b.jsonl \
    --human-path none \
    --json-name results_summary_gemma4_e2b_qwen35_9b.json \
    --md-name results_summary_gemma4_e2b_qwen35_9b.md
fi

if [[ ! -f "$DATA_DIR/train_manifest.json" ]]; then
  say "stopping loaded ollama models before training"
  ollama ps | awk 'NR>1 && $1 != "" {print $1}' | while read -r loaded; do
    ollama stop "$loaded" || true
  done

  say "prefetch $MLX_MODEL"
  "$MLX_PY" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("$MLX_MODEL")
print("prefetched")
PY

  train_once() {
    "$PY" main.py train-qlora \
      --config "$DATA_DIR/lora_config.yaml" \
      --python-bin "$MLX_PY"
  }

  say "qlora batch_size=$(awk '/^batch_size:/{print $2}' "$DATA_DIR/lora_config.yaml")"
  set +e
  train_once
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    if grep -E -i -q "out of memory|OutOfMemory|kIOGPUCommandBufferCallbackError" "$DATA_DIR/training_stdout.log"; then
      say "batch 4 OOM; retrying batch 1"
      rm -rf "$ADAPTER_DIR"
      mkdir -p "$ADAPTER_DIR"
      "$PY" - <<'PY'
from pathlib import Path
import yaml
path = Path("data/qlora_gemma4_e2b/lora_config.yaml")
cfg = yaml.safe_load(path.read_text())
cfg["batch_size"] = 1
path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
note = Path("data/qlora_gemma4_e2b/batch_size_note.txt")
note.write_text(
    "batch_size is 1, not 4. Batch size 4 ran out of Metal memory on this "
    "48 GB M5 Pro while training Gemma 4 E2B at max sequence 2048. Rank, "
    "scale, dropout, iters 600, num_layers 35, lr 1e-4, and the training "
    "rows are unchanged.\n",
    encoding="utf-8",
)
PY
      train_once
    else
      say "training failed without an OOM signature"
      exit "$rc"
    fi
  else
    printf '%s\n' "batch_size 4 fit on this Mac Mini. Rank 16, scale 2.0, dropout 0.05, iters 600, num_layers 35, lr 1e-4, max sequence 2048, seed 42." \
      > "$DATA_DIR/batch_size_note.txt"
  fi
fi
test -f "$DATA_DIR/train_manifest.json"
say "training manifest ready"

"$PY" - <<'PY'
import json
import shutil
from pathlib import Path

adapter = Path("models/gemma4_e2b_qlora_adapters")
log_path = Path("data/qlora_gemma4_e2b/training_log.jsonl")
vals = {}
if log_path.exists():
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") == "val":
            vals[int(event["iter"])] = float(event["val_loss"])
saved = {}
for path in adapter.glob("*_adapters.safetensors"):
    step = int(path.name.split("_", 1)[0])
    if step in vals:
        saved[step] = vals[step]
chosen = min(saved, key=saved.get) if saved else None
if chosen is not None:
    src = adapter / f"{chosen:07d}_adapters.safetensors"
    if src.exists():
        shutil.copyfile(src, adapter / "adapters.safetensors")
report = {
    "selected_iter": chosen,
    "selected_val_loss": None if chosen is None else saved[chosen],
    "source": None if chosen is None else f"{chosen:07d}_adapters.safetensors",
    "rule": "lowest validation loss among save_every checkpoints",
    "val_at_saved_iters": {str(k): v for k, v in sorted(saved.items())},
    "best_val_any_iter": min(vals.values()) if vals else None,
    "best_val_any_iter_at": min(vals, key=vals.get) if vals else None,
}
Path("data/qlora_gemma4_e2b/selected_checkpoint.json").write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(report))
PY

if [[ ! -f "$FUSED_DIR/config.json" ]]; then
  say "fuse adapter"
  model_id="$("$MLX_PY" -c 'import yaml; print(yaml.safe_load(open("data/qlora_gemma4_e2b/lora_config.yaml"))["model"])')"
  set +e
  "$MLX_PY" -m mlx_lm fuse \
    --model "$model_id" \
    --adapter-path "$ADAPTER_DIR" \
    --save-path "$FUSED_DIR" \
    --dequantize
  fuse_rc=$?
  set -e
  if [[ $fuse_rc -ne 0 ]]; then
    say "fuse --dequantize failed; retrying without it"
    rm -rf "$FUSED_DIR"
    "$MLX_PY" -m mlx_lm fuse \
      --model "$model_id" \
      --adapter-path "$ADAPTER_DIR" \
      --save-path "$FUSED_DIR"
    printf '%s\n' "mlx_lm fuse rejected --dequantize for this Gemma 4 checkpoint. Fused without --dequantize." \
      > "$DATA_DIR/fuse_note.txt"
  fi
fi
test -f "$FUSED_DIR/config.json"

if ! ollama list | awk 'NR>1 {print $1}' | grep -qx "$FT_OLLAMA"; then
  say "ollama create $FT_OLLAMA"
  show="$(ollama show "$BASE_OLLAMA" --modelfile || true)"
  renderer="$(printf '%s\n' "$show" | awk '/^RENDERER /{print $2; exit}')"
  parser="$(printf '%s\n' "$show" | awk '/^PARSER /{print $2; exit}')"
  {
    printf 'FROM %s\n' "$ROOT/$FUSED_DIR"
    if [[ -n "$renderer" ]]; then printf 'RENDERER %s\n' "$renderer"; fi
    if [[ -n "$parser" ]]; then printf 'PARSER %s\n' "$parser"; fi
  } > "$MODELFILE"
  ollama create "$FT_OLLAMA" -f "$MODELFILE"
fi

SHIM_PORT=11435
SHIM_URL="http://127.0.0.1:${SHIM_PORT}/api/chat"
printf '%s\n' "Ollama 0.40 cannot run the fused Gemma 4 checkpoint: layers 15-34 have no k_proj because num_kv_shared_layers is 20. ollama create imported the weights, then /api/chat returned 500 (layer 15: missing attention k projection). Fine-tuned generation uses scripts/mlx_ollama_shim.py, which loads models/gemma4_e2b_qlora_fused with mlx_lm and speaks Ollama /api/chat on 127.0.0.1:${SHIM_PORT}. The baseline still used ollama gemma4:e2b-mlx." \
  > "$DATA_DIR/serve_note.txt"

start_shim() {
  if curl -fsS "http://127.0.0.1:${SHIM_PORT}/health" >/dev/null 2>&1; then
    return
  fi
  ollama ps | awk 'NR>1 && $1 != "" {print $1}' | while read -r loaded; do
    ollama stop "$loaded" || true
  done
  say "start mlx shim for fused gemma4"
  nohup "$MLX_PY" scripts/mlx_ollama_shim.py \
    --model "$ROOT/$FUSED_DIR" \
    --port "$SHIM_PORT" > "$DATA_DIR/mlx_shim.log" 2>&1 &
  echo $! > "$DATA_DIR/mlx_shim.pid"
  for _ in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:${SHIM_PORT}/health" >/dev/null 2>&1; then
      return
    fi
    sleep 2
  done
  say "FAILED: mlx shim did not become healthy"
  tail -40 "$DATA_DIR/mlx_shim.log" || true
  exit 1
}

stop_shim() {
  if [[ -f "$DATA_DIR/mlx_shim.pid" ]]; then
    kill "$(cat "$DATA_DIR/mlx_shim.pid")" >/dev/null 2>&1 || true
    rm -f "$DATA_DIR/mlx_shim.pid"
  fi
}

start_shim
say "smoke fused model via mlx shim"
smoke="$(curl -fsS "$SHIM_URL" -d "$(printf '{"model":"%s","think":false,"stream":false,"messages":[{"role":"user","content":"Say hi in three words."}],"options":{"temperature":0,"num_predict":32}}' "$FT_OLLAMA")")"
printf '%s\n' "$smoke" > "$DATA_DIR/ft_smoke.json"
"$PY" - <<'PY'
import json
from pathlib import Path
raw = json.loads(Path("data/qlora_gemma4_e2b/ft_smoke.json").read_text())
content = str(raw.get("message", {}).get("content") or "").strip()
if len(content) < 2:
    raise SystemExit(f"empty fine-tuned smoke response: {raw}")
print(content)
PY

if [[ ! -f eval/outputs_zero_shot_ft_gemma4_e2b.jsonl || "$(lines eval/outputs_zero_shot_ft_gemma4_e2b.jsonl)" -ne 60 ]]; then
  say "fine-tuned generation"
  OLLAMA_URL="$SHIM_URL" "$PY" main.py baselines \
    --model "$FT_OLLAMA" \
    --zs-out eval/outputs_zero_shot_ft_gemma4_e2b.jsonl \
    --rag-out eval/outputs_rag_ft_gemma4_e2b.jsonl
fi
stop_shim
test "$(lines eval/outputs_zero_shot_ft_gemma4_e2b.jsonl)" -eq 60
test "$(lines eval/outputs_rag_ft_gemma4_e2b.jsonl)" -eq 60

if [[ ! -f eval/judge_scores_ft_gemma4_e2b_qwen35_9b.jsonl || "$(lines eval/judge_scores_ft_gemma4_e2b_qwen35_9b.jsonl)" -ne 120 ]]; then
  say "fine-tuned judge qwen3.5:9b"
  "$PY" main.py judge \
    --model qwen3.5:9b \
    --zs-path eval/outputs_zero_shot_ft_gemma4_e2b.jsonl \
    --rag-path eval/outputs_rag_ft_gemma4_e2b.jsonl \
    --out-path eval/judge_scores_ft_gemma4_e2b_qwen35_9b.jsonl
fi
test "$(lines eval/judge_scores_ft_gemma4_e2b_qwen35_9b.jsonl)" -eq 120

"$PY" main.py metrics \
  --judge-path eval/judge_scores_ft_gemma4_e2b_qwen35_9b.jsonl \
  --zs-path eval/outputs_zero_shot_ft_gemma4_e2b.jsonl \
  --rag-path eval/outputs_rag_ft_gemma4_e2b.jsonl \
  --human-path none \
  --json-name results_summary_ft_gemma4_e2b_qwen35_9b.json \
  --md-name results_summary_ft_gemma4_e2b_qwen35_9b.md

say "compare models"
"$PY" -m src.compare_models \
  --base-judge eval/judge_scores_gemma4_e2b_qwen35_9b.jsonl \
  --ft-judge eval/judge_scores_ft_gemma4_e2b_qwen35_9b.jsonl \
  --secondary-base-judge eval/__no_secondary_gemma__.jsonl \
  --secondary-ft-judge eval/__no_secondary_gemma_ft__.jsonl \
  --base-zs eval/outputs_zero_shot_gemma4_e2b.jsonl \
  --base-rag eval/outputs_rag_gemma4_e2b.jsonl \
  --ft-zs eval/outputs_zero_shot_ft_gemma4_e2b.jsonl \
  --ft-rag eval/outputs_rag_ft_gemma4_e2b.jsonl \
  --train-manifest "$DATA_DIR/train_manifest.json" \
  --training-log "$DATA_DIR/training_log.jsonl" \
  --out-json eval/model_comparison_gemma4_e2b.json \
  --out-md eval/model_comparison_gemma4_e2b.md \
  --base-label "$BASE_OLLAMA" \
  --ft-label "$FT_OLLAMA" \
  --judge-label "qwen3.5:9b" \
  --secondary-judge-label "none"

"$PY" - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("eval/model_comparison_gemma4_e2b.json").read_text())
boot = report["bootstrap_cis"]
pooled = boot["pooled_all"]
zs = boot["zero_shot_all"]
rag = boot["rag_all"]
wins = report["win_loss"]["overall"]
manifest = json.loads(Path("data/qlora_gemma4_e2b/train_manifest.json").read_text())
selected = json.loads(Path("data/qlora_gemma4_e2b/selected_checkpoint.json").read_text())
batch_note = Path("data/qlora_gemma4_e2b/batch_size_note.txt").read_text().strip()
cfg = manifest.get("config") or {}

def fmt_ci(item):
    lo, hi = item["ci95"]
    return f"[{lo:+.3f}, {hi:+.3f}]"

helped = "helped" if pooled["statistically_significant"] and pooled["delta_mean"] > 0 else "did not clearly help"
sig = "The interval excludes zero." if pooled["statistically_significant"] else "The interval includes zero."
text = f"""# Did QLoRA help `gemma4:e2b-mlx`?

Judge is `qwen3.5:9b` only, on the same 60-prompt golden set (N=120 scored rows). Side-by-side scores are in `eval/model_comparison_gemma4_e2b.md`. Training config is `data/qlora_gemma4_e2b/lora_config.yaml`.

Fine-tuning {helped}. Pooled correctness moved from {pooled['base_mean']:.3f} to {pooled['ft_mean']:.3f} ({pooled['delta_mean']:+.3f}, 95% CI {fmt_ci(pooled)}). {sig} Zero-shot moved from {zs['base_mean']:.3f} to {zs['ft_mean']:.3f} ({zs['delta_mean']:+.3f}, 95% CI {fmt_ci(zs)}). RAG moved from {rag['base_mean']:.3f} to {rag['ft_mean']:.3f} ({rag['delta_mean']:+.3f}, 95% CI {fmt_ci(rag)}). {wins['improved']} prompts improved, {wins['tied']} tied, and {wins['regressed']} regressed (net {wins['net_wins']:+d}).

The earlier `llama3.2:3b` run under the same judge moved less and was not significant: pooled 2.692 to 2.825 (+0.133, CI [-0.092, +0.358]). Issue #5 (`qwen3.5:0.8b-mlx`) did help: pooled 2.375 to 2.700 (+0.325, CI [+0.083, +0.575]), with the gain in zero-shot (+0.650) and RAG unchanged (3.533, CI [-0.333, +0.333]).

## Setup

Same rows as `data/qlora` (`data/qlora_gemma4_e2b`), rank {cfg.get('lora_parameters', {}).get('rank', 16)}, scale {cfg.get('lora_parameters', {}).get('scale', 2.0)}, dropout {cfg.get('lora_parameters', {}).get('dropout', 0.05)}, {cfg.get('iters', 600)} iterations, num_layers {cfg.get('num_layers')}, learning rate {cfg.get('learning_rate')}, max sequence {cfg.get('max_seq_length')}, seed {cfg.get('seed')}. {batch_note} Wall time was {manifest.get('wall_time_s')} s. Validation loss went from {manifest.get('initial_val_loss')} to a best of {manifest.get('best_val_loss')} at iteration {manifest.get('best_iter')}. The fused adapter is iteration {selected.get('selected_iter')} (val {selected.get('selected_val_loss')}). Base weights are `{cfg.get('model')}`. Ollama 0.40 imported a tag named `gemma4-qlora:e2b`, then failed at runtime because layers 15-34 omit `k_proj` (`num_kv_shared_layers` is 20). Fine-tuned answers were generated by `mlx_lm` through `scripts/mlx_ollama_shim.py`, which keeps that KV sharing. Baseline answers still came from `ollama` `gemma4:e2b-mlx`.
"""
Path("eval/gemma4_e2b_note.md").write_text(text, encoding="utf-8")
print(text)
PY

say "DONE"
