"""Self-distillation / Voc_FT-distillation trainer for pruned SpectralHTDemucsVoc frontier models.

Follows the winning recipe from C/RESULTS.md & Dichroic Voc_FT:
  - Warm-start from LS-refit sliced htdemucs_ft vocals checkpoint (or directly slice on launch)
  - Online teacher: Voc_FT_litert (full-band 17.6 kHz, 13.54 dB pub) on every random crop
  - Loss: waveform L1 + multi-resolution STFT magnitude L1 (band-limited to student's dim_f!)
  - EMA 0.999, AdamW + cosine decay + warmup, bf16 autocast, optional p_remix augmentation
  - Folds FixedGroupNorm1 and exports clean fp32/fp16 ONNX for our custom WebGPU & WASM engines

Usage:
    python htd/distill_htd.py --cfg configs/htd_point.json --init inits/point.pt \
        --teacher inits/vocft_t512.onnx --corpus data/corpus --eval_dir data/sets --out runs/point
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from htd.arch import HtdConfig, SpectralHTDemucsVoc, export_onnx
from src.vocft_core import VocFtOnnxWrapper, demix, sdr


class MultiResSTFTLoss(nn.Module):
    def __init__(self, ffts=(512, 1024, 2048), max_hz: float = 22050.0, sr: int = 44100):
        super().__init__()
        self.ffts = ffts
        self.max_hz = max_hz
        self.sr = sr

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred, target: [B, 2, L]
        B, C, L = pred.shape
        p = pred.float().reshape(B * C, L)
        t = target.float().reshape(B * C, L)
        loss = 0.0
        for n in self.ffts:
            win = torch.hann_window(n, device=p.device)
            kp = max(1, int(n * self.max_hz / self.sr))
            sp = torch.stft(p, n, n // 4, window=win, return_complex=True)[:, :kp, :].abs()
            st = torch.stft(t, n, n // 4, window=win, return_complex=True)[:, :kp, :].abs()
            loss = loss + F.l1_loss(sp, st) / (st.mean() + 1e-4)
        return loss / len(self.ffts)


def bandlimit_wav(wav: torch.Tensor, dim_f: int, n_fft: int = 4096, hop: int = 1024) -> torch.Tensor:
    """Zero out frequencies above student's dim_f so the student isn't penalized for out-of-band energy."""
    B, C, L = wav.shape
    win = torch.hann_window(n_fft, periodic=True, device=wav.device)
    z = torch.stft(wav.float().reshape(B * C, L), n_fft, hop, window=win, center=True, return_complex=True)
    if dim_f < z.shape[1]:
        z[:, dim_f:, :] = 0
    return torch.istft(z, n_fft, hop, window=win, center=True, length=L).view(B, C, L)


def sample_batch(shards: list[np.ndarray], bs: int, L: int, p_remix: float = 0.3) -> torch.Tensor:
    out = np.empty((bs, 2, L), dtype=np.float32)
    for b in range(bs):
        sh = random.choice(shards)
        i = random.randrange(sh.shape[0])
        s0 = random.randrange(0, sh.shape[2] - L + 1)
        x = sh[i, :, s0 : s0 + L].astype(np.float32) * (1.0 / 32768.0)
        if random.random() < 0.5:
            x = x[::-1].copy()
        if random.random() < p_remix:
            sh2 = random.choice(shards)
            j = random.randrange(sh2.shape[0])
            s1 = random.randrange(0, sh2.shape[2] - L + 1)
            x2 = sh2[j, :, s1 : s1 + L].astype(np.float32) * (1.0 / 32768.0)
            g = random.uniform(0.25, 0.75)
            x = g * x + (1.0 - g) * x2
        gain = 10.0 ** (random.uniform(-6.0, 3.0) / 20.0)
        out[b] = x * gain
    return torch.from_numpy(out)


@torch.no_grad()
def eval_model(model: SpectralHTDemucsVoc, eval_dir: str, device: str, max_clips: int = 10, val_clips: list[np.ndarray] | None = None, teacher: VocFtOnnxWrapper | None = None) -> dict[str, float]:
    import soundfile as sf

    model.eval()
    chunk = model.chunk

    def run_all(parts):
        outs = []
        for j in range(0, len(parts), 4):
            batch = torch.from_numpy(np.stack(parts[j : j + 4])).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = model(batch)
            outs.extend(list(y.float().cpu().numpy()))
        return outs

    res = {}
    if val_clips and teacher is not None:
        v_sdrs = []
        L_t = teacher.chunk
        for x in val_clips[:max_clips]:
            # Score student vs Voc_FT_litert teacher on full-band waveform (exact same 7.78s chunk)
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            # Pad x to teacher.chunk if shorter
            if xt.shape[-1] < L_t:
                xt_pad = F.pad(xt, (0, L_t - xt.shape[-1]))
            else:
                xt_pad = xt[:, :, :L_t]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yt = teacher(xt_pad)[:, :, :chunk].float()
                ys = model(xt[:, :, :chunk]).float()
            v_sdrs.append(sdr(yt[0, :, 4096:-4096].cpu().numpy(), ys[0, :, 4096:-4096].cpu().numpy()))
        if v_sdrs:
            res["val_vs_vft"] = round(float(np.mean(v_sdrs)), 3)

    if eval_dir and os.path.isdir(eval_dir):
        for s in ("musdb30", "cc30"):
            sp = os.path.join(eval_dir, s)
            if not os.path.isdir(sp):
                continue
            clips = sorted(os.listdir(sp))[:max_clips]
            vals = []
            for c in clips:
                mp, vp = os.path.join(sp, c, "mixture.flac"), os.path.join(sp, c, "vocals.flac")
                if not (os.path.exists(mp) and os.path.exists(vp)):
                    continue
                x, _ = sf.read(mp, dtype="float32", always_2d=True)
                y, _ = sf.read(vp, dtype="float32", always_2d=True)
                vals.append(sdr(y.T, demix(np.ascontiguousarray(x.T), chunk, 1.0, run_all)))
            if vals:
                res[s] = round(float(np.mean(vals)), 3)
        if "musdb30" in res and "cc30" in res:
            res["pub"] = round(0.5 * (res["musdb30"] + res["cc30"]), 3)
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="JSON config file or inline JSON for HtdConfig")
    ap.add_argument("--init", required=True, help="LS-refit warm-start .pt state_dict")
    ap.add_argument("--teacher", required=True, help="Voc_FT_litert core ONNX path")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--eval_dir", default="")
    ap.add_argument("--val_dir", default="", help="Directory of held-out .npy clips for val_vs_vft SDR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=2.8)
    ap.add_argument("--max_steps", type=int, default=45000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--p_remix", type=float, default=0.35)
    ap.add_argument("--eval_every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cfg_dict = json.load(open(a.cfg)) if os.path.exists(a.cfg) else json.loads(a.cfg)
    cfg = HtdConfig.from_dict(cfg_dict)
    student = SpectralHTDemucsVoc(cfg).to(dev)
    sd = torch.load(a.init, map_location=dev, weights_only=False)
    student.load_state_dict(sd.get("ema", sd.get("model", sd)), strict=True)
    ema = copy.deepcopy(student).eval()

    teacher = VocFtOnnxWrapper(a.teacher).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    val_clips = []
    if a.val_dir and os.path.isdir(a.val_dir):
        val_clips = [np.load(p) for p in sorted(glob.glob(os.path.join(a.val_dir, "clip_*.npy")))]

    max_hz = cfg.dim_f * (44100.0 / 4096.0)
    stft_loss_fn = MultiResSTFTLoss(max_hz=max_hz).to(dev)

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=1e-4)
    t_start = time.time()
    log_f = open(os.path.join(a.out, "log.jsonl"), "a")

    # Wait for first corpus shard
    while True:
        paths = sorted(glob.glob(os.path.join(a.corpus, "shard_*.npy")) + glob.glob(os.path.join(a.corpus, "part_*.npy")))
        paths = [p for p in paths if not p.endswith(".tmp.npy") and not p.endswith(".writing.npy")]
        if paths:
            break
        time.sleep(5)
    shards = [np.load(p, mmap_mode="r") for p in paths]

    L = student.chunk
    L_t = teacher.chunk
    # Log step-0 baseline before training starts
    if val_clips:
        ev0 = eval_model(ema, a.eval_dir, dev, max_clips=20, val_clips=val_clips, teacher=teacher)
        ev0.update({"step": 0, "min": 0.0})
        log_f.write(json.dumps(ev0) + "\n"); log_f.flush()
    step = 0
    while step < a.max_steps and (time.time() - t_start) < a.hours * 3600:
        if step % 500 == 0:
            new_paths = [p for p in sorted(glob.glob(os.path.join(a.corpus, "shard_*.npy")) + glob.glob(os.path.join(a.corpus, "part_*.npy"))) if not p.endswith((".tmp.npy", ".writing.npy"))]
            if len(new_paths) > len(shards):
                loaded = []
                for p in new_paths:
                    try:
                        loaded.append(np.load(p, mmap_mode="r"))
                    except FileNotFoundError:
                        continue
                if len(loaded) > len(shards):
                    shards = loaded

        # Cosine LR with warmup
        if step < a.warmup:
            lr = a.lr * (step + 1) / a.warmup
        else:
            prog = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
            lr = a.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        wav = sample_batch(shards, a.bs, max(L, L_t), p_remix=a.p_remix).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tgt_full = teacher(wav[:, :, :L_t])[:, :, :L].float()
            tgt = bandlimit_wav(tgt_full, cfg.dim_f)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = student(wav[:, :, :L])
            loss_l1 = F.l1_loss(pred.float(), tgt)
            loss_stft = stft_loss_fn(pred, tgt)
            loss = loss_l1 + 0.1 * loss_stft
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        opt.step()

        with torch.no_grad():
            decay = min(0.999, (step + 10) / (step + 100))
            for pe, ps in zip(ema.parameters(), student.parameters()):
                pe.mul_(decay).add_(ps, alpha=1.0 - decay)

        step += 1
        if step % 200 == 0:
            rec = {"step": step, "loss": round(float(loss), 5), "l1": round(float(loss_l1), 5), "lr": round(lr, 7), "min": round((time.time() - t_start) / 60, 1)}
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
        if step % a.eval_every == 0:
            ev = eval_model(ema, a.eval_dir, dev, max_clips=12, val_clips=val_clips, teacher=teacher)
            ev.update({"step": step, "min": round((time.time() - t_start) / 60, 1)})
            log_f.write(json.dumps(ev) + "\n"); log_f.flush()
            torch.save({"step": step, "cfg": cfg.to_dict(), "model": student.state_dict(), "ema": ema.state_dict()}, os.path.join(a.out, "latest.pt"))

    # Final full eval + folded ONNX export
    ev_full = eval_model(ema, a.eval_dir, dev, max_clips=50, val_clips=val_clips, teacher=teacher)
    ev_full.update({"step": step, "final": True, "min": round((time.time() - t_start) / 60, 1)})
    log_f.write(json.dumps(ev_full) + "\n"); log_f.flush(); log_f.close()
    torch.save({"step": step, "cfg": cfg.to_dict(), "ema": ema.state_dict()}, os.path.join(a.out, "final_ema.pt"))
    export_onnx(ema.cpu(), os.path.join(a.out, "core.onnx"), fold_gn=True)
    print("DONE:", json.dumps(ev_full))


if __name__ == "__main__":
    main()
