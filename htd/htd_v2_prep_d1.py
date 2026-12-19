"""Build a GN-folded d1 init (enc d1, no decoder DConvs, L0-1 GroupNorm folded) by cutting the trained
HTD_8k_ASR_GN down to HTD_8k_d1's shape and recalibrating the fixed GroupNorm stats on 20 non-eval clips."""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.ablation_prep_r1 import make_ctrl
from htd.htd_v2_calib import calibrate_gn_from_parent
from htd.v2_train import eval_clip_set_fp32, load_clip_set

PARENT = os.path.join(ROOT, "results/htd_v2/runs_s2b/HTD_8k_ASR_GN/final_ema.pt")
OUT = os.path.join(ROOT, "results/htd_v2/inits_d1/HTD_8k_d1_GN.pt")


def main():
    torch.set_num_threads(4)
    cfg = make_ctrl(dim_f=768, tpool=4, t_hidden_scale=2.0,
                    dconv_enc=("d1_gn_fixed", "d1_gn_fixed", "d1", "d1"), dconv_dec=("none",) * 4)
    parent, m = calibrate_gn_from_parent(PARENT, cfg)
    clips2 = load_clip_set(os.path.join(ROOT, "data", "sets", "musdb30"))[:2]
    p, _, _ = eval_clip_set_fp32(parent, clips2, "cpu", eval_bs=2)
    g, _, _ = eval_clip_set_fp32(m, clips2, "cpu", eval_bs=2)
    info = {"parent": "HTD_8k_ASR_GN", "parent_2clip": p, "step0_2clip": g, "params_m": round(sum(x.numel() for x in m.parameters()) / 1e6, 3)}
    torch.save({"cfg": cfg.to_dict(), "model": m.state_dict(), "source": "HTD_8k_ASR_GN", "method": "cut_to_d1_calibrated_20clips", "step0_2clip_info": info}, OUT)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
