#!/bin/bash
# Generalized 8-GPU HTD v2 stage runner for Lium pod.
# 1. Installs deps, downloads FULL corpus BEFORE any training starts.
# 2. Launches all jobs in the plan JSON in parallel (1 GPU per job), with per-job step/lr/screen params
#    and final fp32 eval on musdb30 + win_a + win_b.
set -euo pipefail

WORK=$(pwd)
CONFIG_JSON=${1:-$WORK/stage_plan.json}
DATA_DIR=${DATA_DIR:-$WORK/data}
CORPUS_DIR="$DATA_DIR/corpus"
MUSDB_DIR="$DATA_DIR/musdb30"
WIN_A_DIR="$DATA_DIR/musdb30_win_a"
WIN_B_DIR="$DATA_DIR/musdb30_win_b"
VAL_DIR="$DATA_DIR/val_clips"
RUNS_DIR=${RUNS_DIR:-$WORK/runs}
SONGS=${SONGS:-1800}
FETCH_WORKERS=${FETCH_WORKERS:-32}
CORPUS_SEED=${CORPUS_SEED:-2026}

mkdir -p "$CORPUS_DIR" "$RUNS_DIR"

if [ -f "$WORK/.env" ]; then
  set -a
  source "$WORK/.env"
  set +a
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: HF_TOKEN not set in $WORK/.env" >&2
  exit 1
fi

echo "== [$(date -Is)] Hardware check =="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpus:', torch.cuda.device_count())"

echo "== [$(date -Is)] Installing lightweight deps if missing =="
python3 -c "import onnx, onnx2torch, soundfile, huggingface_hub, scipy" 2>/dev/null || \
  (pip install -q --no-deps onnx2torch && pip install -q onnx soundfile huggingface_hub scipy)

which ffmpeg >/dev/null 2>&1 || {
  echo "Installing ffmpeg..."
  (apt-get update -qq && apt-get install -y -qq ffmpeg) || true
}

echo "== [$(date -Is)] Downloading FULL corpus ($SONGS songs, $FETCH_WORKERS workers, seed $CORPUS_SEED) BEFORE training =="
if [ ! -f "$CORPUS_DIR/CORPUS_COMPLETE" ]; then
  rm -rf "$CORPUS_DIR"/*
  python3 "$WORK/src/fetch_corpus.py" \
    --bucket KTibow/lyric-asr-audio \
    --out "$CORPUS_DIR" \
    --tmp_dir /tmp/dichroic_v2_fetch \
    --songs "$SONGS" \
    --workers "$FETCH_WORKERS" \
    --seed "$CORPUS_SEED" \
    > "$RUNS_DIR/fetch_corpus.log" 2>&1
  rm -f "$CORPUS_DIR"/part_*.npy "$CORPUS_DIR"/*.tmp.npy "$CORPUS_DIR"/*.writing.npy
  python3 - "$CORPUS_DIR" <<'PY'
import glob, numpy as np, sys
ps = sorted(glob.glob(sys.argv[1] + "/shard_*.npy"))
tot = sum(np.load(p, mmap_mode="r").shape[0] for p in ps)
print(f"CORPUS READY: {len(ps)} shards, {tot} excerpts ({tot*16/3600:.2f} hours)")
assert len(ps) > 0 and tot >= 500, f"Too few excerpts: {tot}"
PY
  touch "$CORPUS_DIR/CORPUS_COMPLETE"
else
  echo "Corpus already complete."
fi

echo "== [$(date -Is)] Launching all jobs from $CONFIG_JSON =="
python3 - "$CONFIG_JSON" "$WORK" "$CORPUS_DIR" "$MUSDB_DIR" "$WIN_A_DIR" "$WIN_B_DIR" "$VAL_DIR" "$RUNS_DIR" <<'PY'
import json, os, subprocess, sys

cfg_path, work, corpus, musdb_dir, win_a_dir, win_b_dir, val_dir, runs_dir = sys.argv[1:]
plan = json.load(open(cfg_path))
d = plan["defaults"]
teacher = os.path.join(work, plan["teacher"])
jobs = plan["jobs"]
stage = plan.get("stage", "v2")

extra_parts = []
if os.path.isdir(win_a_dir):
    extra_parts.append(f"win_a:{win_a_dir}")
if os.path.isdir(win_b_dir):
    extra_parts.append(f"win_b:{win_b_dir}")
extra_eval_arg = ",".join(extra_parts)

def resolve_init(work, spec):
    if spec.startswith("direct:"):
        return "direct:" + os.path.join(work, spec[len("direct:"):])
    return os.path.join(work, spec)

procs = []
for j in jobs:
    gpu = str(j["gpu"])
    name = j["name"]
    seed = j["seed"]
    out_dir = os.path.join(runs_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    cfg_file = os.path.join(out_dir, "cfg.json")
    json.dump(j["cfg"], open(cfg_file, "w"), indent=2)

    max_steps = j.get("max_steps", d["max_steps"])
    bs = j.get("bs", d["bs"])
    lr = j.get("lr", d["lr"])
    lr_min_ratio = j.get("lr_min_ratio", d.get("lr_min_ratio", 0.05))
    warmup = j.get("warmup", d["warmup"])
    eval_every = j.get("eval_every", d["eval_every"])
    p_remix = j.get("p_remix", d.get("p_remix", 0.35))
    screen_step = j.get("screen_step", 0)
    screen_ctrl = j.get("screen_ctrl", "")
    screen_ctrl_dir = os.path.join(runs_dir, screen_ctrl) if screen_ctrl else ""
    screen_thresh = j.get("screen_thresh", 0.25)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable, os.path.join(work, "htd", "v2_train.py"),
        "--name", name,
        "--stage", str(stage),
        "--cfg", cfg_file,
        "--init", resolve_init(work, j["init"]),
        "--teacher", teacher,
        "--corpus", corpus,
        "--musdb_dir", musdb_dir,
        "--extra_eval_dirs", extra_eval_arg,
        "--val_dir", val_dir,
        "--out", out_dir,
        "--max_steps", str(max_steps),
        "--bs", str(bs),
        "--lr", str(lr),
        "--lr_min_ratio", str(lr_min_ratio),
        "--warmup", str(warmup),
        "--p_remix", str(p_remix),
        "--eval_every", str(eval_every),
        "--seed", str(seed),
        "--screen_step", str(screen_step),
        "--screen_ctrl_dir", screen_ctrl_dir,
        "--screen_thresh", str(screen_thresh),
    ]
    log_p = os.path.join(out_dir, "train.log")
    f = open(log_p, "w")
    p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    procs.append((gpu, name, p, log_p))
    print(f"[GPU {gpu}] launched {name} (seed={seed}, steps={max_steps}, bs={bs}, lr={lr}, screen={screen_step}, PID {p.pid})", flush=True)

codes = {}
for gpu, name, p, log_p in procs:
    rc = p.wait()
    codes[name] = rc
    print(f"[GPU {gpu}] {name} exited with code {rc}", flush=True)

print("ALL_DONE:", json.dumps(codes), flush=True)
with open(os.path.join(runs_dir, "ALL_DONE"), "w") as af:
    json.dump(codes, af)
sys.exit(0 if all(c == 0 for c in codes.values()) else 1)
PY
echo "== [$(date -Is)] STAGE COMPLETE =="
