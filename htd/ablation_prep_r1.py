"""Prepare Round 1 ablation configs, direct HTDemucs-sliced init checkpoints, and pre-training oracle predictions.

Every Round 1 arm starts from the EXACT same source weights (htdemucs_ft vocals 04573f0d-f3cf25b2.th)
with no LS-refit distortion on shared weights.
Also computes pre-refit quality_oracle.py structural SNR (including dim_f=2048 via raw clips) and logs
Round 1 pre-training predictions to results/ablation/predictions.jsonl.
"""
from __future__ import annotations

import gc
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/kendell/Code/dichroic")
from htd.arch import HtdConfig, SpectralHTDemucsVoc
from htd.quality_oracle import (
    CKPT_PATH,
    CLIPS_DIR,
    CALIB_OUT,
    Q_FULL_K,
    eval_config,
    load_teacher,
    precompute_teacher_calib,
    predict_pub,
    wav_to_spec,
)

ROOT = "/home/kendell/Code/dichroic"
OUT_ROOT = os.path.join(ROOT, "results", "ablation")
INITS_DIR = os.path.join(OUT_ROOT, "inits_r1")
PLAN_OUT = os.path.join(OUT_ROOT, "plan_r1.json")
PRED_OUT = os.path.join(OUT_ROOT, "predictions.jsonl")


def make_ctrl(**overrides) -> HtdConfig:
    d = dict(
        dim_f=1024,
        dim_t=336,
        chs=(48, 96, 192, 384),
        dconv_enc=("full", "full", "full", "full"),
        dconv_dec=("full", "full", "full", "full"),
        dec_rw_k=(3, 3, 3, 3),
        dconv_act="gelu",
        dconv_comp=8,
        tpool=2,
        keep_layers=(0, 2, 4),
        bot_dim=512,
        t_hidden_scale=4.0,
        t_heads=8,
    )
    d.update(overrides)
    return HtdConfig(**d)


R1_ARMS = [
    ("r1_ctrl_s42",       0, 42, "control",     "Control (11k, 48-96-192-384, full DConv, 3L 0/2/4, tp2, FFN4x) seed 42", make_ctrl()),
    ("r1_ctrl_s43",       1, 43, "control",     "Control seed 43 (seed-noise replicate)",                                   make_ctrl()),
    ("r1_fullband_2048",  2, 42, "putback",     "Put back full band: dim_f=2048 (22.0 kHz)",                                make_ctrl(dim_f=2048)),
    ("r1_tpool1",         3, 42, "putback",     "Put back tpool=1 (no temporal pooling before transformer)",                make_ctrl(tpool=1)),
    ("r1_dec_none",       4, 42, "cut",         "Cut all 4 decoder DConvs: dconv_dec=(none,none,none,none)",                make_ctrl(dconv_dec=("none", "none", "none", "none"))),
    ("r1_dec_no_top2",    5, 42, "cut",         "Cut top 2 decoder DConvs (L0,L1): dconv_dec=(none,none,full,full)",        make_ctrl(dconv_dec=("none", "none", "full", "full"))),
    ("r1_enc_d1",         6, 42, "cut",         "Cut encoder DConv to 1 sub-block: dconv_enc=(d1,d1,d1,d1)",                make_ctrl(dconv_enc=("d1", "d1", "d1", "d1"))),
    ("r1_tpool4",         7, 42, "cut",         "Cut temporal pooling to tpool=4",                                          make_ctrl(tpool=4)),
]


def build_oracle_cache_2048():
    """Load calib/score specs at 2048 bins directly from raw clips so oracle supports dim_f up to 2048."""
    clips = sorted(glob.glob(os.path.join(CLIPS_DIR, "clip_*.npy")))
    assert len(clips) >= 18
    win = torch.hann_window(4096, periodic=True)

    def load_s(ps):
        wavs = torch.stack([torch.from_numpy(np.load(p)) for p in ps], dim=0)
        return wav_to_spec(wavs, 2048, win), wavs.shape[-1]

    calib_specs, L = load_s(clips[:4])
    score_specs, _ = load_s(clips[8:18])
    # Reuse existing channel energies from teacher_cache.pt (dim_f independent channel indices)
    old = torch.load(os.path.join(ROOT, "htd", "cache", "teacher_cache.pt"), map_location="cpu", weights_only=False)
    return {
        "L": L,
        "calib_specs": calib_specs,
        "score_specs": score_specs,
        "enc_energy": old["enc_energy"],
        "bot_energy": old["bot_energy"],
        "ffn_energy": old["ffn_energy"],
    }


class Bank2048:
    def __init__(self, cache):
        self.cache = cache
        self.n_calib = 4
        self.n_score = 10
        self.bank = {}

    def get(self, K: int):
        if K not in self.bank:
            self.bank.clear()
            gc.collect()
            tk = load_teacher(K)
            tc = precompute_teacher_calib(tk, self.cache["calib_specs"][:4, :, :K, :])
            ts = []
            with torch.no_grad():
                for i in range(0, 10, 2):
                    ts.append(tk.core(self.cache["score_specs"][i : i + 2, :, :K, :]))
            self.bank[K] = (tk, tc, torch.cat(ts, dim=0))
        return self.bank[K]


def main():
    torch.set_num_threads(4)
    os.makedirs(INITS_DIR, exist_ok=True)

    # 1. Create direct-sliced init checkpoints (deduplicated by arch name)
    saved_inits = {}
    jobs = []
    for name, gpu, seed, kind, desc, cfg in R1_ARMS:
        arch_key = "r1_ctrl" if name.startswith("r1_ctrl_") else name
        init_rel = f"inits/{arch_key}.pt"
        init_path = os.path.join(INITS_DIR, f"{arch_key}.pt")
        if arch_key not in saved_inits:
            m = SpectralHTDemucsVoc(cfg).eval()
            m.load_from_htdemucs_ckpt(CKPT_PATH)
            pm = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)
            torch.save({"cfg": cfg.to_dict(), "model": m.state_dict(), "source": "04573f0d-f3cf25b2.th", "method": "direct_slice"}, init_path)
            saved_inits[arch_key] = pm
            print(f"[INIT] {arch_key:20s} params={pm:.3f}M -> {init_path}", flush=True)
            del m
            gc.collect()
        jobs.append({
            "gpu": gpu,
            "name": name,
            "arch": arch_key,
            "seed": seed,
            "kind": kind,
            "desc": desc,
            "cfg": cfg.to_dict(),
            "init": init_rel,
            "params_m": saved_inits[arch_key],
        })

    plan = {
        "round": 1,
        "teacher": "inits/vocft_t512.onnx",
        "defaults": {"bs": 6, "lr": 3e-4, "p_remix": 0.35},
        "jobs": jobs,
    }
    with open(PLAN_OUT, "w") as f:
        json.dump(plan, f, indent=2)
    print(f"Wrote {PLAN_OUT}", flush=True)

    # 2. Compute pre-refit oracle structural SNR & legacy predictions for Round 1 (before training!)
    calib = json.load(open(CALIB_OUT))
    cache = build_oracle_cache_2048()
    bank = Bank2048(cache)
    seen_arch = set()
    preds = []
    for j in sorted(jobs, key=lambda x: x["cfg"]["dim_f"]):
        if j["arch"] in seen_arch:
            continue
        seen_arch.add(j["arch"])
        cfg = HtdConfig.from_dict(j["cfg"])
        sc = eval_config(bank, cfg, return_student=False)
        # Legacy oracle only had Q_FULL_K up to 1536; note 2048 as extrapolated
        if cfg.dim_f in Q_FULL_K:
            legacy_pub = predict_pub(sc["snr_struct"], cfg.dim_f, calib)
            legacy_delta_vs_ctrl = round(legacy_pub - Q_FULL_K[1024], 3)
        else:
            legacy_pub = None
            legacy_delta_vs_ctrl = None
        rec = {
            "round": 1,
            "stage": "pre_refit_legacy",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "arch": j["arch"],
            "name": j["name"],
            "kind": j["kind"],
            "cfg": j["cfg"],
            "snr_struct": sc["snr_struct"],
            "snr_spec": sc["snr_spec"],
            "legacy_pub_pred": legacy_pub,
            "legacy_delta_vs_ctrl": legacy_delta_vs_ctrl,
            "note": "Pre-training structural SNR from htd/quality_oracle.py (same-K teacher, tpool=2). Refit on musdb30 deltas begins after Round 1.",
        }
        preds.append(rec)
        print(f"[ORACLE R1 pre-refit] {j['arch']:20s} snr_struct={sc['snr_struct']:7.3f} dB  legacy_d_pub={legacy_delta_vs_ctrl}", flush=True)

    with open(PRED_OUT, "w") as f:
        for r in preds:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(preds)} pre-training predictions to {PRED_OUT}", flush=True)


if __name__ == "__main__":
    main()
