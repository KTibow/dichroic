#!/bin/bash
# Bootstrap & launch 8-GPU HTDemucs Pareto frontier distillation on a Lium pod (e.g. 8x RTX 3090 or 8x RTX 5090).
set -euo pipefail

WORK=$(pwd)
DATA_DIR=${DATA_DIR:-$WORK/data}
CORPUS_DIR="$DATA_DIR/corpus"
RUNS_DIR=${RUNS_DIR:-$WORK/runs}
SONGS=${SONGS:-4800}
FETCH_WORKERS=${FETCH_WORKERS:-24}
HOURS=${HOURS:-0.67}
MAX_STEPS=${MAX_STEPS:-15000}
EVAL_EVERY=${EVAL_EVERY:-1500}
BS=${BS:-6}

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

echo "== Hardware check =="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpus:', torch.cuda.device_count())"

echo "== Installing lightweight deps if missing =="
python3 -c "import onnx, onnx2torch, soundfile, huggingface_hub, scipy" 2>/dev/null || \
  (pip install -q --no-deps onnx2torch && pip install -q onnx soundfile huggingface_hub scipy)

which ffmpeg >/dev/null 2>&1 || {
  echo "Installing ffmpeg..."
  (apt-get update -qq && apt-get install -y -qq ffmpeg) || true
}

echo "== Starting streaming corpus fetcher ($SONGS songs, $FETCH_WORKERS workers) =="
python3 "$WORK/src/fetch_corpus.py" \
  --bucket KTibow/lyric-asr-audio \
  --out "$CORPUS_DIR" \
  --tmp_dir /tmp/dichroic_htd_fetch \
  --songs "$SONGS" \
  --workers "$FETCH_WORKERS" \
  > "$RUNS_DIR/fetch_corpus.log" 2>&1 &
FETCH_PID=$!
echo "Corpus fetcher PID: $FETCH_PID"

echo "== Launching 8-GPU HTDemucs frontier distillation (HOURS=$HOURS, MAX_STEPS=$MAX_STEPS) =="
python3 - "$WORK/htd/configs/lineup_htd_8gpu.json" "$WORK" "$CORPUS_DIR" "$DATA_DIR/val_clips" "$RUNS_DIR" "$HOURS" "$MAX_STEPS" "$EVAL_EVERY" "$BS" <<'PY'
import json, os, subprocess, sys

cfg_path, work, corpus, val_dir, runs_dir, hours, max_steps, eval_every, bs = sys.argv[1:]
cfg = json.load(open(cfg_path))
d = cfg["defaults"]
teacher = os.path.join(work, cfg["teacher"])

procs = []
for j in cfg["jobs"]:
    gpu = str(j["gpu"])
    name = j["name"]
    out_dir = os.path.join(runs_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    cfg_file = os.path.join(out_dir, "cfg.json")
    json.dump(j["cfg"], open(cfg_file, "w"), indent=2)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable, os.path.join(work, "htd", "distill_htd.py"),
        "--cfg", cfg_file,
        "--init", os.path.join(work, j["init"]),
        "--teacher", teacher,
        "--corpus", corpus,
        "--val_dir", val_dir,
        "--out", out_dir,
        "--hours", str(hours),
        "--max_steps", str(max_steps),
        "--bs", str(bs),
        "--lr", str(d["lr"]),
        "--warmup", str(d["warmup"]),
        "--p_remix", str(d["p_remix"]),
        "--eval_every", str(eval_every),
        "--seed", str(d["seed"]),
    ]
    log_p = os.path.join(out_dir, "train.log")
    f = open(log_p, "w")
    p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    procs.append((gpu, name, p, log_p))
    print(f"[GPU {gpu}] launched {name} (PID {p.pid}) -> {log_p}", flush=True)

codes = {}
for gpu, name, p, log_p in procs:
    rc = p.wait()
    codes[name] = rc
    print(f"[GPU {gpu}] {name} exited with code {rc}", flush=True)

print("ALL_8_DONE:", json.dumps(codes), flush=True)
sys.exit(0 if all(c == 0 for c in codes.values()) else 1)
PY

kill $FETCH_PID 2>/dev/null || true
echo "== ALL 8 HTDEMUCS RUNS COMPLETE =="
