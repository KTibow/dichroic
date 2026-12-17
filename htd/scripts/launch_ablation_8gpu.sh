#!/bin/bash
# Controlled 8-GPU ablation runner for Lium pod.
# 1. Installs deps, downloads FULL corpus BEFORE any training starts.
# 2. Runs a quick throughput test on the slowest arms to verify VRAM and pick max_steps (unless MAX_STEPS is forced).
# 3. Launches all 8 arms with identical corpus, identical max_steps, and exact 50-clip musdb30 eval at every checkpoint.
set -euo pipefail

WORK=$(pwd)
CONFIG_JSON=${1:-$WORK/ablation_plan.json}
DATA_DIR=${DATA_DIR:-$WORK/data}
CORPUS_DIR="$DATA_DIR/corpus"
MUSDB_DIR="$DATA_DIR/musdb30"
VAL_DIR="$DATA_DIR/val_clips"
RUNS_DIR=${RUNS_DIR:-$WORK/runs}
SONGS=${SONGS:-1800}
FETCH_WORKERS=${FETCH_WORKERS:-32}
TRAIN_MINUTES=${TRAIN_MINUTES:-50}
FORCE_MAX_STEPS=${FORCE_MAX_STEPS:-0}
FORCE_BS=${FORCE_BS:-0}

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

echo "== [$(date -Is)] Downloading FULL corpus ($SONGS songs, $FETCH_WORKERS workers, seed 2026) BEFORE training =="
if [ ! -f "$CORPUS_DIR/CORPUS_COMPLETE" ]; then
  rm -rf "$CORPUS_DIR"/*
  python3 "$WORK/src/fetch_corpus.py" \
    --bucket KTibow/lyric-asr-audio \
    --out "$CORPUS_DIR" \
    --tmp_dir /tmp/dichroic_ablation_fetch \
    --songs "$SONGS" \
    --workers "$FETCH_WORKERS" \
    --seed 2026 \
    > "$RUNS_DIR/fetch_corpus.log" 2>&1
  # Verify no partial/tmp files remain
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

echo "== [$(date -Is)] Throughput test & step count selection =="
python3 - "$CONFIG_JSON" "$WORK" "$CORPUS_DIR" "$MUSDB_DIR" "$VAL_DIR" "$RUNS_DIR" "$TRAIN_MINUTES" "$FORCE_MAX_STEPS" "$FORCE_BS" <<'PY'
import json, math, os, subprocess, sys

cfg_path, work, corpus, musdb_dir, val_dir, runs_dir, train_min_s, force_steps_s, force_bs_s = sys.argv[1:]
train_min = float(train_min_s)
force_steps = int(force_steps_s)
force_bs = int(force_bs_s)

plan = json.load(open(cfg_path))
d = plan["defaults"]
teacher = os.path.join(work, plan["teacher"])
jobs = plan["jobs"]

# Pick up to 3 heaviest jobs (largest dim_f, smallest tpool, full dconv) to benchmark throughput + VRAM
def heaviness(j):
    c = j["cfg"]
    return (c["dim_f"], -c["tpool"], sum(m == "full" for m in c["dconv_dec"]))

bench_jobs = sorted(jobs, key=heaviness, reverse=True)[:3]
bs_candidates = [force_bs] if force_bs > 0 else [d.get("bs", 6), 4]

def resolve_init(work, spec):
    if spec.startswith("direct:"):
        return "direct:" + os.path.join(work, spec[len("direct:"):])
    return os.path.join(work, spec)

chosen_bs = None
bench_results = {}
for bs in bs_candidates:
    procs = []
    for gi, j in enumerate(bench_jobs):
        tmp_out = os.path.join(runs_dir, f"_bench_{j['name']}")
        os.makedirs(tmp_out, exist_ok=True)
        cf = os.path.join(tmp_out, "cfg.json")
        json.dump(j["cfg"], open(cf, "w"))
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        cmd = [
            sys.executable, os.path.join(work, "htd", "ablation_train.py"),
            "--name", j["name"], "--round", str(plan["round"]),
            "--cfg", cf, "--init", resolve_init(work, j["init"]),
            "--teacher", teacher, "--corpus", corpus, "--musdb_dir", musdb_dir,
            "--out", tmp_out, "--bs", str(bs), "--bench_steps", "20", "--seed", "42",
        ]
        procs.append((j["name"], subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    ok = True
    res = {}
    for name, p in procs:
        out, _ = p.communicate()
        if p.returncode != 0:
            print(f"[BENCH bs={bs}] {name} FAILED (rc={p.returncode}):\n{out[-600:]}", flush=True)
            ok = False
        else:
            for line in out.splitlines():
                if line.startswith("BENCH:"):
                    res[name] = json.loads(line.split("BENCH:", 1)[1].strip())
                    print(f"[BENCH bs={bs}] {res[name]}", flush=True)
    if ok and len(res) == len(bench_jobs):
        chosen_bs = bs
        bench_results = res
        break

assert chosen_bs is not None, "All batch sizes failed benchmark!"
min_spm = min(r["steps_per_min"] for r in bench_results.values())

if force_steps > 0:
    max_steps = force_steps
else:
    # Reserve ~2.5 min for 5x full 50-clip evals + ONNX export
    eff_min = max(10.0, train_min - 2.5)
    raw_steps = int(min_spm * eff_min)
    # Round to multiple of 400 so 4 equal eval intervals (25/50/75/100%) are exact
    max_steps = max(1200, (raw_steps // 400) * 400)

eval_every = max(400, max_steps // 4)
warmup = max(200, min(500, max_steps // 10))
est_min = round(max_steps / min_spm + 2.5, 1)

meta = {
    "round": plan["round"],
    "bs": chosen_bs,
    "max_steps": max_steps,
    "eval_every": eval_every,
    "warmup": warmup,
    "lr": d["lr"],
    "p_remix": d["p_remix"],
    "min_steps_per_min": min_spm,
    "est_slowest_min": est_min,
    "bench": bench_results,
}
json.dump(meta, open(os.path.join(runs_dir, "round_meta.json"), "w"), indent=2)
print("CHOSEN_SCHEDULE:", json.dumps(meta), flush=True)

procs = []
for j in jobs:
    gpu = str(j["gpu"])
    name = j["name"]
    seed = j["seed"]
    out_dir = os.path.join(runs_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    cfg_file = os.path.join(out_dir, "cfg.json")
    json.dump(j["cfg"], open(cfg_file, "w"), indent=2)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable, os.path.join(work, "htd", "ablation_train.py"),
        "--name", name,
        "--round", str(plan["round"]),
        "--cfg", cfg_file,
        "--init", resolve_init(work, j["init"]),
        "--teacher", teacher,
        "--corpus", corpus,
        "--musdb_dir", musdb_dir,
        "--val_dir", val_dir,
        "--out", out_dir,
        "--max_steps", str(max_steps),
        "--bs", str(chosen_bs),
        "--lr", str(d["lr"]),
        "--warmup", str(warmup),
        "--p_remix", str(d["p_remix"]),
        "--eval_every", str(eval_every),
        "--seed", str(seed),
    ]
    log_p = os.path.join(out_dir, "train.log")
    f = open(log_p, "w")
    p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    procs.append((gpu, name, p, log_p))
    print(f"[GPU {gpu}] launched {name} (seed={seed}, steps={max_steps}, bs={chosen_bs}, PID {p.pid})", flush=True)

codes = {}
for gpu, name, p, log_p in procs:
    rc = p.wait()
    codes[name] = rc
    print(f"[GPU {gpu}] {name} exited with code {rc}", flush=True)

print("ALL_8_DONE:", json.dumps(codes), flush=True)
with open(os.path.join(runs_dir, "ALL_DONE"), "w") as af:
    json.dump(codes, af)
sys.exit(0 if all(c == 0 for c in codes.values()) else 1)
PY
echo "== [$(date -Is)] ROUND COMPLETE =="
