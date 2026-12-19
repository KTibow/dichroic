"""Calibrate Stage 2B GN-folded init checkpoints from trained 15k Stage 2A live-GN bases on 20 non-eval clips,
verify step-0 2-clip musdb30 scores, and write results/htd_v2/plan_s2b.json.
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
from htd.ablation_prep_r1 import make_ctrl
from htd.htd_v2_calib import calibrate_gn_from_parent
from htd.v2_train import eval_clip_set_fp32, load_clip_set

OUT_DIR = os.path.join(ROOT, "results", "htd_v2")
S2A_DIR = os.path.join(OUT_DIR, "runs_s2a")
INITS_DIR = os.path.join(OUT_DIR, "inits_s2b")
PLAN_OUT = os.path.join(OUT_DIR, "plan_s2b.json")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    torch.set_num_threads(4)
    os.makedirs(INITS_DIR, exist_ok=True)
    clips2 = load_clip_set(os.path.join(ROOT, "data", "sets", "musdb30"))[:2]

    GN_HR = ("gn_fixed", "gn_fixed", "full", "full")
    GN_ALL = ("gn_fixed", "gn_fixed", "gn_fixed", "gn_fixed")

    # (gpu, name, role, parent_s2a_name, lr, seed, cfg, shared_init_key_or_None)
    specs = [
        (0, "HTD_16k_GN",          "family_core",    "HTD_16k_Full",      1.5e-4, 42, make_ctrl(dim_f=1536, dconv_enc=GN_HR, dconv_dec=GN_HR), None),
        (1, "HTD_11k_GN",          "family_core",    "HTD_11k_Full_s43",  1.5e-4, 42, make_ctrl(dim_f=1024, dconv_enc=GN_HR, dconv_dec=GN_HR), None),
        (2, "HTD_11k_Fast_GN",     "family_core",    "HTD_11k_Fast_Base", 1.5e-4, 42, make_ctrl(dim_f=1024, tpool=4, t_hidden_scale=2.0, dconv_enc=GN_HR, dconv_dec=GN_HR), None),
        (3, "HTD_8k_ASR_GN",       "family_core",    "HTD_8k_ASR_Base",   1.5e-4, 42, make_ctrl(dim_f=768,  tpool=4, t_hidden_scale=2.0, dconv_enc=GN_HR, dconv_dec=GN_HR), None),
        (4, "HTD_16k_Fast_GN",     "family_bonus",   "HTD_16k_Fast_Base", 1.5e-4, 42, make_ctrl(dim_f=1536, tpool=4, t_hidden_scale=2.0, dconv_enc=GN_HR, dconv_dec=GN_HR), None),
        (5, "HTD_16k_GN_lr3e4",    "lr_ablation",    "HTD_16k_Full",      3.0e-4, 42, make_ctrl(dim_f=1536, dconv_enc=GN_HR, dconv_dec=GN_HR), "HTD_16k_GN"),
        (6, "HTD_8k_ASR_gn_all",   "gn_all_check",   "HTD_8k_ASR_Base",   1.5e-4, 42, make_ctrl(dim_f=768,  tpool=4, t_hidden_scale=2.0, dconv_enc=GN_ALL, dconv_dec=GN_ALL), None),
        (7, "HTD_11k_Fast_gn_all", "gn_all_check",   "HTD_11k_Fast_Base", 1.5e-4, 42, make_ctrl(dim_f=1024, tpool=4, t_hidden_scale=2.0, dconv_enc=GN_ALL, dconv_dec=GN_ALL), None),
    ]

    jobs = []
    calib_report = {}
    pm_cache = {}

    for gpu, name, role, parent_name, lr, seed, cfg, share_key in specs:
        assert 40 not in cfg.chs and all((ch // cfg.dconv_comp) != 40 for ch in cfg.chs)
        init_name = share_key if share_key else name
        out_pt = os.path.join(INITS_DIR, f"{init_name}.pt")
        parent_pt = os.path.join(S2A_DIR, parent_name, "final_ema.pt")
        assert os.path.exists(parent_pt), f"Missing parent {parent_pt}"

        if init_name not in pm_cache:
            if os.path.exists(out_pt):
                ck = torch.load(out_pt, map_location="cpu", weights_only=False)
                pm_cache[init_name] = round(sum(v.numel() for v in ck["model"].values()) / 1e6, 3)
                calib_report[init_name] = ck.get("step0_2clip_info")
                del ck
                gc.collect()
                print(f"[S2B INIT] {init_name:22s} reused existing ({pm_cache[init_name]:.3f}M)", flush=True)
            else:
                parent, gn_m = calibrate_gn_from_parent(parent_pt, cfg)
                p50, _, _ = eval_clip_set_fp32(parent, clips2, "cpu", eval_bs=2)
                g50, _, _ = eval_clip_set_fp32(gn_m, clips2, "cpu", eval_bs=2)
                pm = round(sum(p.numel() for p in gn_m.parameters()) / 1e6, 3)
                info = {"parent": parent_name, "parent_2clip": p50, "step0_2clip": g50, "delta_2clip": round(g50 - p50, 4)}
                torch.save({"cfg": cfg.to_dict(), "model": gn_m.state_dict(), "source": parent_name, "method": "calibrated_from_trained_15k_base_20clips", "step0_2clip_info": info}, out_pt)
                pm_cache[init_name] = pm
                calib_report[init_name] = info
                print(f"[S2B INIT] {init_name:22s} from {parent_name:18s} params={pm:.3f}M 2clip={g50:.3f} vs {p50:.3f} ({g50-p50:+.3f} dB) (RSS={rss_mb():.0f} MB)", flush=True)
                del parent, gn_m
                gc.collect()

        jobs.append({
            "gpu": gpu,
            "name": name,
            "role": role,
            "parent": parent_name,
            "seed": seed,
            "lr": lr,
            "cfg": cfg.to_dict(),
            "init": f"inits/{init_name}.pt",
            "params_m": pm_cache[init_name],
        })

    plan = {
        "stage": "s2b",
        "teacher": "inits/vocft_t512.onnx",
        "defaults": {
            "bs": 6,
            "lr": 1.5e-4,
            "lr_min_ratio": 0.02,
            "warmup": 600,
            "p_remix": 0.35,
            "max_steps": 15000,
            "eval_every": 3000,
        },
        "calib_2clip_report": calib_report,
        "jobs": jobs,
    }
    json.dump(plan, open(PLAN_OUT, "w"), indent=2)
    print(f"Wrote {PLAN_OUT} ({len(jobs)} jobs, peak RSS={rss_mb():.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
