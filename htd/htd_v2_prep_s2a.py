"""Prepare Stage 2A live-GN base init checkpoints and plan_s2a.json (8 GPUs, 15,000 steps each).

Direct-slices FFN 4x models directly from 04573f0d-f3cf25b2.th; importance-slices FFN 2x models
from 04573f0d-f3cf25b2.th using htd/cache/teacher_cache.pt (exact same method as ablation R2/R3).
"""
from __future__ import annotations

import gc
import json
import os
import sys

import torch

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.ablation_prep_r1 import make_ctrl
from htd.arch import HtdConfig, SpectralHTDemucsVoc
from htd.quality_oracle import TEACHER_CACHE, init_student_sliced, load_teacher, select_indices

OUT_DIR = os.path.join(ROOT, "results", "htd_v2")
INITS_DIR = os.path.join(OUT_DIR, "inits_s2a")
PLAN_OUT = os.path.join(OUT_DIR, "plan_s2a.json")


def build_ffn2x_init(cfg: HtdConfig, out_path: str) -> float:
    cache = torch.load(TEACHER_CACHE, map_location="cpu", weights_only=False)
    tk = load_teacher(cfg.dim_f)
    idx = select_indices(tk, cfg, cache)
    s = init_student_sliced(tk, cfg, idx)
    pm = round(sum(p.numel() for p in s.parameters()) / 1e6, 3)
    torch.save({"cfg": cfg.to_dict(), "model": s.state_dict(), "source": "04573f0d-f3cf25b2.th", "method": "direct_slice_ffn_importance"}, out_path)
    print(f"[S2A INIT] {os.path.basename(out_path):26s} dim_f={cfg.dim_f} tp={cfg.tpool} ffn={cfg.t_hidden_scale} params={pm:.3f}M", flush=True)
    del tk, s, cache
    gc.collect()
    return pm


def main():
    os.makedirs(INITS_DIR, exist_ok=True)
    cfg_16k_full = make_ctrl(dim_f=1536)
    cfg_11k_full = make_ctrl(dim_f=1024)
    cfg_11k_fast = make_ctrl(dim_f=1024, tpool=4, t_hidden_scale=2.0)
    cfg_8k_asr = make_ctrl(dim_f=768, tpool=4, t_hidden_scale=2.0)
    cfg_16k_fast = make_ctrl(dim_f=1536, tpool=4, t_hidden_scale=2.0)

    # Verify zero 40-channel layers anywhere (Snapdragon X1 Elite WebGPU rule)
    for c in (cfg_16k_full, cfg_11k_full, cfg_11k_fast, cfg_8k_asr, cfg_16k_fast):
        assert 40 not in c.chs and all((ch // c.dconv_comp) != 40 for ch in c.chs)

    # Build FFN 2x importance-sliced inits from 04573f0d
    pm_11k_fast = build_ffn2x_init(cfg_11k_fast, os.path.join(INITS_DIR, "HTD_11k_Fast_Base.pt"))
    pm_8k_asr = build_ffn2x_init(cfg_8k_asr, os.path.join(INITS_DIR, "HTD_8k_ASR_Base.pt"))
    pm_16k_fast = build_ffn2x_init(cfg_16k_fast, os.path.join(INITS_DIR, "HTD_16k_Fast_Base.pt"))

    # Parameter counts for direct-loaded FFN 4x models
    pm_16k_full = round(sum(p.numel() for p in SpectralHTDemucsVoc(cfg_16k_full).parameters()) / 1e6, 3)
    pm_11k_full = round(sum(p.numel() for p in SpectralHTDemucsVoc(cfg_11k_full).parameters()) / 1e6, 3)

    jobs = [
        {"gpu": 0, "name": "HTD_16k_Full",       "role": "family_core",  "seed": 42, "lr": 3e-4, "cfg": cfg_16k_full.to_dict(), "init": "direct:inits/04573f0d-f3cf25b2.th", "params_m": pm_16k_full},
        {"gpu": 1, "name": "HTD_11k_Full",       "role": "stage2a_base", "seed": 42, "lr": 3e-4, "cfg": cfg_11k_full.to_dict(), "init": "direct:inits/04573f0d-f3cf25b2.th", "params_m": pm_11k_full},
        {"gpu": 2, "name": "HTD_11k_Fast_Base",  "role": "stage2a_base", "seed": 42, "lr": 3e-4, "cfg": cfg_11k_fast.to_dict(), "init": "inits/HTD_11k_Fast_Base.pt",        "params_m": pm_11k_fast},
        {"gpu": 3, "name": "HTD_8k_ASR_Base",    "role": "stage2a_base", "seed": 42, "lr": 3e-4, "cfg": cfg_8k_asr.to_dict(),   "init": "inits/HTD_8k_ASR_Base.pt",          "params_m": pm_8k_asr},
        {"gpu": 4, "name": "HTD_16k_Fast_Base",  "role": "stage2a_base", "seed": 42, "lr": 3e-4, "cfg": cfg_16k_fast.to_dict(), "init": "inits/HTD_16k_Fast_Base.pt",        "params_m": pm_16k_fast},
        {"gpu": 5, "name": "HTD_16k_Full_s43",   "role": "seed_rep",     "seed": 43, "lr": 3e-4, "cfg": cfg_16k_full.to_dict(), "init": "direct:inits/04573f0d-f3cf25b2.th", "params_m": pm_16k_full},
        {"gpu": 6, "name": "HTD_11k_Full_s43",   "role": "seed_rep",     "seed": 43, "lr": 3e-4, "cfg": cfg_11k_full.to_dict(), "init": "direct:inits/04573f0d-f3cf25b2.th", "params_m": pm_11k_full},
        {"gpu": 7, "name": "HTD_16k_Full_lr2e4", "role": "lr_ablation",  "seed": 42, "lr": 2e-4, "cfg": cfg_16k_full.to_dict(), "init": "direct:inits/04573f0d-f3cf25b2.th", "params_m": pm_16k_full},
    ]

    plan = {
        "stage": "s2a",
        "teacher": "inits/vocft_t512.onnx",
        "defaults": {
            "bs": 6,
            "lr": 3e-4,
            "lr_min_ratio": 0.03,
            "warmup": 800,
            "p_remix": 0.35,
            "max_steps": 15000,
            "eval_every": 3000,
        },
        "jobs": jobs,
    }
    json.dump(plan, open(PLAN_OUT, "w"), indent=2)
    print(f"Wrote {PLAN_OUT} ({len(jobs)} jobs)")


if __name__ == "__main__":
    main()
