"""Prepare Stage 1 race init checkpoints and executable plan from results/ablation/plan_race.json.

Each init is built one at a time with explicit gc.collect() to stay well under 2.0 GB RSS on the 8 GB host.
Verifies step-0 2-clip musdb30 score for every calibrated/sliced arm before renting!
"""
from __future__ import annotations

import gc
import json
import os
import resource
import sys

import torch

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.arch import HtdConfig, SpectralHTDemucsVoc
from htd.htd_v2_calib import calibrate_gn_from_parent, slice_from_parent
from htd.v2_train import eval_clip_set_fp32, load_clip_set

PLAN_IN = os.path.join(ROOT, "results", "ablation", "plan_race.json")
OUT_DIR = os.path.join(ROOT, "results", "htd_v2")
INITS_DIR = os.path.join(OUT_DIR, "inits_race")
PLAN_OUT = os.path.join(OUT_DIR, "plan_race_exec.json")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    torch.set_num_threads(4)
    os.makedirs(INITS_DIR, exist_ok=True)
    raw = json.load(open(PLAN_IN))
    clips2 = load_clip_set(os.path.join(ROOT, "data", "sets", "musdb30"))[:2]

    ctrl_by_family = {j["family"]: j["name"] for j in raw["jobs"] if j["role"] == "matched_control"}
    exec_jobs = []
    step0_report = {}

    for j in raw["jobs"]:
        name = j["name"]
        cfg = HtdConfig.from_dict(j["cfg"])
        parent_abs = os.path.join(ROOT, j["parent_ckpt"])
        out_pt = os.path.join(INITS_DIR, f"{name}.pt")
        method = j["init_method"]

        if os.path.exists(out_pt):
            print(f"[RACE INIT] {name} already exists at {out_pt}", flush=True)
            ck_ex = torch.load(out_pt, map_location="cpu", weights_only=False)
            pm = round(sum(v.numel() for v in ck_ex["model"].values()) / 1e6, 3)
            step0_report[name] = ck_ex.get("step0_2clip_info")
            del ck_ex
            gc.collect()
        elif method == "resume_weights":
            ck = torch.load(parent_abs, map_location="cpu", weights_only=False)
            m = SpectralHTDemucsVoc(cfg).eval()
            m.load_state_dict(ck["ema"], strict=True)
            m50, _, _ = eval_clip_set_fp32(m, clips2, "cpu", eval_bs=2)
            pm = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)
            info = {"method": method, "parent": j["parent_ckpt"], "step0_2clip": m50}
            torch.save({"cfg": cfg.to_dict(), "model": m.state_dict(), "source": j["parent_ckpt"], "method": method, "step0_2clip_info": info}, out_pt)
            step0_report[name] = info
            print(f"[RACE INIT] {name:24s} ({method}) params={pm:.3f}M 2clip={m50:.3f} dB (RSS={rss_mb():.0f} MB)", flush=True)
            del ck, m
            gc.collect()
        elif method in ("calibrate_gn_fixed_20clips", "calibrate_gn_fixed_L01_20clips"):
            parent, gn_m = calibrate_gn_from_parent(parent_abs, cfg)
            p50, _, _ = eval_clip_set_fp32(parent, clips2, "cpu", eval_bs=2)
            g50, _, _ = eval_clip_set_fp32(gn_m, clips2, "cpu", eval_bs=2)
            pm = round(sum(p.numel() for p in gn_m.parameters()) / 1e6, 3)
            info = {"method": method, "parent": j["parent_ckpt"], "parent_2clip": p50, "step0_2clip": g50, "delta_2clip": round(g50 - p50, 4)}
            torch.save({"cfg": cfg.to_dict(), "model": gn_m.state_dict(), "source": j["parent_ckpt"], "method": method, "step0_2clip_info": info}, out_pt)
            step0_report[name] = info
            print(f"[RACE INIT] {name:24s} ({method}) params={pm:.3f}M 2clip={g50:.3f} vs parent {p50:.3f} ({g50-p50:+.3f} dB) (RSS={rss_mb():.0f} MB)", flush=True)
            del parent, gn_m
            gc.collect()
        elif method == "importance_slice_from_parent":
            # Compare direct importance slice vs importance slice + LS refit on 2 clips, keep better init!
            parent, s_ls = slice_from_parent(parent_abs, cfg, do_ls_refit=True)
            p50, _, _ = eval_clip_set_fp32(parent, clips2, "cpu", eval_bs=2)
            ls50, _, _ = eval_clip_set_fp32(s_ls, clips2, "cpu", eval_bs=2)
            del parent
            gc.collect()
            _, s_dir = slice_from_parent(parent_abs, cfg, do_ls_refit=False)
            dir50, _, _ = eval_clip_set_fp32(s_dir, clips2, "cpu", eval_bs=2)
            if ls50 >= dir50:
                chosen, chosen_m, chosen_s = "importance_slice+ls_refit", s_ls, ls50
                del s_dir
            else:
                chosen, chosen_m, chosen_s = "importance_slice_direct", s_dir, dir50
                del s_ls
            gc.collect()
            pm = round(sum(p.numel() for p in chosen_m.parameters()) / 1e6, 3)
            info = {"method": chosen, "parent": j["parent_ckpt"], "parent_2clip": p50, "direct_2clip": dir50, "ls_2clip": ls50, "step0_2clip": chosen_s}
            torch.save({"cfg": cfg.to_dict(), "model": chosen_m.state_dict(), "source": j["parent_ckpt"], "method": chosen, "step0_2clip_info": info}, out_pt)
            step0_report[name] = info
            print(f"[RACE INIT] {name:24s} ({chosen}) params={pm:.3f}M 2clip={chosen_s:.3f} (dir={dir50:.3f}, ls={ls50:.3f}, par={p50:.3f}) (RSS={rss_mb():.0f} MB)", flush=True)
            del chosen_m
            gc.collect()
        else:
            raise ValueError(f"Unknown init_method: {method}")

        is_ctrl = j["role"] == "matched_control"
        exec_jobs.append({
            "gpu": j["gpu"],
            "name": name,
            "family": j["family"],
            "role": j["role"],
            "seed": j["seed"],
            "cfg": j["cfg"],
            "init": f"inits/{name}.pt",
            "params_m": pm,
            "max_steps": raw["protocol"]["max_steps"],
            "eval_every": raw["protocol"]["eval_every"],
            "warmup": raw["protocol"]["warmup"],
            "lr": raw["protocol"]["lr"],
            "bs": raw["protocol"]["bs"],
            "screen_step": raw["protocol"]["screen_step"],
            "screen_ctrl": "" if is_ctrl else ctrl_by_family[j["family"]],
            "screen_thresh": 0.25,
        })

    plan_exec = {
        "stage": "race",
        "teacher": "inits/vocft_t512.onnx",
        "defaults": {
            "bs": raw["protocol"]["bs"],
            "lr": raw["protocol"]["lr"],
            "lr_min_ratio": 0.05,
            "warmup": raw["protocol"]["warmup"],
            "p_remix": 0.35,
            "max_steps": raw["protocol"]["max_steps"],
            "eval_every": raw["protocol"]["eval_every"],
        },
        "step0_2clip_report": step0_report,
        "jobs": exec_jobs,
    }
    json.dump(plan_exec, open(PLAN_OUT, "w"), indent=2)
    print(f"Wrote {PLAN_OUT} ({len(exec_jobs)} jobs, peak RSS={rss_mb():.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
