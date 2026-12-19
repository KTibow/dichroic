"""Deploy, monitor, and incrementally pull weights/results from a Lium 8-GPU HTD v2 pod.

Copies each arm's final_ema.pt, core.onnx, eval_history.jsonl, log.jsonl, summary.json, train.log
immediately as soon as that arm finishes, so nothing is lost if a pod terminates early.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time

LIUM = "/home/kendell/.local/bin/lium"


def run_cmd(cmd: list[str], check: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check, timeout=timeout)


def lium_exec(pod: str, command: str, timeout: int = 120) -> tuple[int, str, str]:
    p = subprocess.run([LIUM, "exec", pod, command], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--pod", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--tar", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--songs", type=int, default=1800)
    ap.add_argument("--corpus_seed", type=int, default=2026)
    ap.add_argument("--monitor_only", action="store_true")
    a = ap.parse_args()

    plan = json.load(open(a.plan))
    arms = [j["name"] for j in plan["jobs"]]
    os.makedirs(a.out_dir, exist_ok=True)
    meta_dir = os.path.join(a.out_dir, f"_{a.stage}_meta")
    os.makedirs(meta_dir, exist_ok=True)

    if not a.monitor_only:
        print(f"[{a.stage}] Preparing /root/work on pod {a.pod}...", flush=True)
        rc, out, err = lium_exec(a.pod, "mkdir -p /root/work")
        assert rc == 0, f"mkdir failed: {err}"

        t0 = time.time()
        print(f"[{a.stage}] Uploading bundle {a.tar} ({os.path.getsize(a.tar)/1e6:.1f} MB)...", flush=True)
        run_cmd([LIUM, "scp", a.pod, a.tar, "/root/work/bundle.tar"], timeout=1200)
        run_cmd([LIUM, "scp", a.pod, "/home/kendell/Code/dichroic/.env", "/root/work/.env"], timeout=120)
        print(f"[{a.stage}] Upload done in {time.time() - t0:.1f}s. Extracting & launching...", flush=True)

        rc, out, err = lium_exec(a.pod, "cd /root/work && tar -xf bundle.tar && rm -f bundle.tar && chmod +x htd/scripts/launch_v2_8gpu.sh", timeout=300)
        assert rc == 0, f"Extract failed: {err}"
        launch_cmd = (
            f"cd /root/work && SONGS={a.songs} CORPUS_SEED={a.corpus_seed} "
            f"bash htd/scripts/launch_v2_8gpu.sh /root/work/stage_plan.json"
        )
        p_l = subprocess.run([LIUM, "exec", a.pod, "-d", "--log", "/root/work/launcher.log", launch_cmd], capture_output=True, text=True, timeout=120)
        print(f"[{a.stage}] Launch rc={p_l.returncode}: {p_l.stdout.strip()} {p_l.stderr.strip()}", flush=True)
        assert p_l.returncode == 0, f"Launch failed: {p_l.stderr}"
    else:
        print(f"[{a.stage}] Attaching monitor to running pod {a.pod}...", flush=True)

    copied = set()
    for arm in arms:
        if os.path.exists(os.path.join(a.out_dir, arm, "final_ema.pt")) and os.path.exists(os.path.join(a.out_dir, arm, "summary.json")):
            copied.add(arm)
    t_launch = time.time()

    check_src = """
import glob, json, os
r = "/root/work/runs"
done = [os.path.basename(os.path.dirname(p)) for p in glob.glob(r + "/*/DONE")]
all_done = os.path.exists(r + "/ALL_DONE")
shards = len(glob.glob("/root/work/data/corpus/shard_*.npy"))
corpus_ok = os.path.exists("/root/work/data/corpus/CORPUS_COMPLETE")
prog = {}
for d in sorted(glob.glob(r + "/*/log.jsonl")):
    lines = [l for l in open(d) if l.strip()]
    prog[os.path.basename(os.path.dirname(d))] = json.loads(lines[-1]) if lines else {}
tail = open("/root/work/launcher.log").read()[-500:] if os.path.exists("/root/work/launcher.log") else ""
print("STATUS_JSON:" + json.dumps({"done": done, "all_done": all_done, "shards": shards, "corpus_ok": corpus_ok, "prog": prog, "tail": tail}))
""".strip()
    check_b64 = base64.b64encode(check_src.encode()).decode()

    while len(copied) < len(arms):
        time.sleep(30)
        elapsed_m = (time.time() - t_launch) / 60.0

        try:
            rc, out, err = lium_exec(a.pod, f"python3 -c 'import base64; exec(base64.b64decode(\"{check_b64}\"))'", timeout=60)
        except Exception as e:
            print(f"[{a.stage} {elapsed_m:4.1f}m] SSH poll error: {e}", flush=True)
            continue

        st = None
        for line in out.splitlines():
            if line.startswith("STATUS_JSON:"):
                st = json.loads(line.split("STATUS_JSON:", 1)[1])
                break
        if st is None:
            print(f"[{a.stage} {elapsed_m:4.1f}m] No status JSON (rc={rc}): {out[-200:]} {err[-200:]}", flush=True)
            continue

        if not st["corpus_ok"]:
            print(f"[{a.stage} {elapsed_m:4.1f}m] Fetching corpus: {st['shards']} shards done...", flush=True)
        else:
            p_str = ", ".join(
                f"{k}:s{v.get('step','?')}" + (f"({v['musdb30_49']:.2f})" if "musdb30_49" in v else "")
                for k, v in sorted(st["prog"].items())
            )
            print(f"[{a.stage} {elapsed_m:4.1f}m] done={len(st['done'])}/{len(arms)} copied={len(copied)}/{len(arms)} | {p_str}", flush=True)

        for arm in sorted(st["done"]):
            if arm in copied:
                continue
            local_arm = os.path.join(a.out_dir, arm)
            os.makedirs(local_arm, exist_ok=True)
            print(f"[{a.stage} {elapsed_m:4.1f}m] Copying finished arm {arm}...", flush=True)
            t_cp = time.time()
            rc_t, _, err_t = lium_exec(a.pod, f"tar -cf /tmp/{arm}.tar -C /root/work/runs {arm}", timeout=180)
            if rc_t != 0:
                print(f"[{a.stage}] Remote tar failed for {arm}: {err_t}", flush=True)
                continue
            local_tar = os.path.join(a.out_dir, f"_{arm}.tar")
            run_cmd([LIUM, "scp", "-d", a.pod, f"/tmp/{arm}.tar", local_tar], timeout=600)
            run_cmd(["tar", "-xf", local_tar, "-C", a.out_dir], timeout=120)
            os.remove(local_tar)
            lium_exec(a.pod, f"rm -f /tmp/{arm}.tar", timeout=30)
            for req in ("final_ema.pt", "core.onnx", "summary.json", "eval_history.jsonl"):
                assert os.path.exists(os.path.join(local_arm, req)), f"Missing {req} in {local_arm}"
            s = json.load(open(os.path.join(local_arm, "summary.json")))
            print(f"[{a.stage} {elapsed_m:4.1f}m] SAVED {arm} in {time.time()-t_cp:.1f}s -> musdb30={s['musdb30']:.4f} (49={s['musdb30_49']:.4f}, 3win49={s.get('musdb30_3win_49')}, step={s['step']}, screened={s.get('screened_out')})", flush=True)
            copied.add(arm)

        if st["all_done"] and len(copied) == len(arms):
            break
        try:
            rc_ps, out_ps, _ = lium_exec(a.pod, "pgrep -f 'launch_v2_8gpu|v2_train|fetch_corpus' | wc -l", timeout=45)
        except Exception as e:
            print(f"[{a.stage} {elapsed_m:4.1f}m] pgrep poll error (retrying): {e}", flush=True)
            continue
        if rc_ps == 0 and out_ps.strip() == "0" and len(st["done"]) < len(arms):
            print(f"[{a.stage}] WARNING: no training/fetch processes running! Launcher tail:\n{st['tail']}", flush=True)
            try:
                run_cmd([LIUM, "scp", "-d", a.pod, "/root/work/launcher.log", os.path.join(meta_dir, "launcher.log")], timeout=60)
            except Exception:
                pass
            sys.exit(1)

    for fn in ("launcher.log", "runs/fetch_corpus.log", "runs/ALL_DONE"):
        try:
            run_cmd([LIUM, "scp", "-d", a.pod, f"/root/work/{fn}", os.path.join(meta_dir, os.path.basename(fn))], timeout=60)
        except Exception:
            pass
    print(f"[{a.stage}] ALL {len(copied)}/{len(arms)} ARMS COPIED SAFELY in {(time.time()-t_launch)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
