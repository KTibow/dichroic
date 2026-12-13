"""Self-distillation of band-cut & pruned Voc_FT students toward online full Voc_FT.

Recipe (validated on musdb30, cc30, and splice30):
- Init from LS-refit student ONNX (or full Voc_FT for pure band-cut 2x).
- BatchNorm running stats strictly frozen at parent's values.
- Online Voc_FT teacher run on every augmented/remixed crop; loss = waveform L1 on kept K bins.
- EMA 0.999, AdamW (wd=0, betas=(0.9, 0.99)), cosine LR with linear warmup.
- Works on both CUDA and AMD ROCm (MI355X).

Usage:
    python src/distill.py --init inits/G2_K2048.ls.onnx --teacher inits/vocft_t512.onnx \
        --K 2048 --corpus /data/corpus --eval_dir /data/sets --out /data/runs/3x_G2 \
        --hours 2.8 --max_steps 40000 --bs 4 --lr 1e-4
"""
import argparse
import copy
import glob
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import onnx
import soundfile as sf
import torch
import torch.nn.functional as F
from onnx import numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vocft_core import VocFtOnnxWrapper, build_init_map, demix, sdr, write_back_onnx  # noqa: E402

NB = 3072


def crop_onnx(src: str, dst: str, K: int):
    """Cuts an MDX core's frequency axis to K bins (if src has more than K bins)."""
    m = onnx.load(src)
    g = m.graph
    init = {i.name: i for i in g.initializer}
    F0 = int(g.input[0].type.tensor_type.shape.dim[2].dim_value)
    if K < F0:
        r = K / F0
        for n in g.node:
            if n.op_type == "MatMul" and n.input[1] in init:
                w = numpy_helper.to_array(init[n.input[1]])
                a, b = w.shape
                w = w[: round(a * r)] if a > b else w[:, : round(b * r)]
                init[n.input[1]].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(w, np.float32), n.input[1]))
        g.input[0].type.tensor_type.shape.dim[2].dim_value = K
        for o in g.output:
            o.type.tensor_type.shape.dim[2].dim_value = K
    del g.value_info[:]
    onnx.checker.check_model(m)
    onnx.save(m, dst)


class Corpus:
    """Lazy memmap corpus reading `<d>/shard_<k>.npy` and streaming `<d>/part_<k>.npy`."""

    def __init__(self, d: str, n_val: int = 24):
        self.d = d
        self.arrs: dict[int, np.ndarray] = {}
        self.val: list[tuple[int, int]] = []
        self.reload()
        ks = [k for k in sorted(self.arrs) if len(self.arrs[k]) >= 2][: n_val // 2]
        self.val = [(k, i) for k in ks for i in range(2)]
        self.reload()

    def reload(self):
        for p in glob.glob(f"{self.d}/part_*.npy") + glob.glob(f"{self.d}/shard_*.npy"):
            m = re.match(r".*/(part|shard)_(\d+)\.npy$", p)
            if not m:
                continue
            k = int(m.group(2))
            if m.group(1) == "part" and os.path.exists(f"{self.d}/shard_{k}.npy"):
                continue
            try:
                a = np.load(p, mmap_mode="r")
            except Exception:
                continue
            if k not in self.arrs or len(a) > len(self.arrs[k]):
                self.arrs[k] = a
        vs = set(self.val)
        self.train = [(k, i) for k, a in self.arrs.items() for i in range(len(a)) if (k, i) not in vs]

    def crop(self, ref: tuple[int, int], n: int, rnd: random.Random, start: int | None = None) -> np.ndarray:
        k, i = ref
        x = self.arrs[k][i]
        s = rnd.randrange(0, x.shape[1] - n + 1) if start is None else start
        return x[:, s : s + n].astype(np.float32) / 32768.0


def eval_set(ema: VocFtOnnxWrapper, eval_dir: str, set_name: str, dev: str, max_clips: int | None = None) -> float:
    set_path = os.path.join(eval_dir, set_name)
    if not os.path.isdir(set_path):
        return float("nan")
    clips = sorted(os.listdir(set_path))
    if max_clips is not None:
        clips = clips[:max_clips]

    def run_all(parts):
        outs = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for j in range(0, len(parts), 4):
                batch = torch.from_numpy(np.stack(parts[j : j + 4])).to(dev)
                outs.extend(list(ema(batch).float().cpu().numpy()))
        return outs

    vals = []
    for c in clips:
        mix_p = os.path.join(set_path, c, "mixture.flac")
        voc_p = os.path.join(set_path, c, "vocals.flac")
        if not (os.path.exists(mix_p) and os.path.exists(voc_p)):
            continue
        x, _ = sf.read(mix_p, dtype="float32", always_2d=True)
        y, _ = sf.read(voc_p, dtype="float32", always_2d=True)
        vals.append(sdr(y.T, demix(np.ascontiguousarray(x.T), ema.chunk, 1.0, run_all)))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--eval_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--max_steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--p_remix", type=float, default=0.3)
    ap.add_argument("--eval_every", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_full_end", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Avoid MIOpen exhaustive conv search + SQLite lock contention on ROCm
    torch.backends.cudnn.benchmark = (torch.version.hip is None)
    dev = "cuda"
    rnd = random.Random(a.seed)

    # Wait briefly if corpus fetcher is still writing initial parts
    for _ in range(120):
        corpus = Corpus(a.corpus, 24)
        if len(corpus.val) >= 8 and len(corpus.train) >= 32:
            break
        print(f"waiting for corpus in {a.corpus} (val={len(corpus.val)}, train={len(corpus.train)})...", flush=True)
        time.sleep(5)
    assert len(corpus.train) >= 32, f"corpus too small: {len(corpus.train)}"

    src = os.path.join(a.out, "init_crop.onnx")
    crop_onnx(a.init, src, a.K)
    student, mp, missing = build_init_map(src)
    assert not missing, f"missing init map params: {missing}"
    student = student.to(dev).train()
    teacher = VocFtOnnxWrapper(a.teacher, dim_f=NB).to(dev).eval().requires_grad_(False)
    ema = copy.deepcopy(student).eval().requires_grad_(False)

    n_fft, hop, K = student.n_fft, student.hop, a.K
    chunk = student.chunk
    win = torch.hann_window(n_fft, periodic=True, device=dev)
    nbins = n_fft // 2 + 1

    def spec(x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        z = torch.stft(x.reshape(B * 2, -1), n_fft, hop, window=win, center=True, return_complex=True)[:, :NB]
        z = z.view(B, 2, NB, -1)
        return torch.stack([z.real, z.imag], 2).reshape(B, 4, NB, -1)

    def wav(y: torch.Tensor, L: int) -> torch.Tensor:
        B, _, k, T = y.shape
        y = y.float().view(B, 2, 2, k, T)
        c = F.pad(torch.complex(y[:, :, 0], y[:, :, 1]), (0, 0, 0, nbins - k))
        return torch.istft(c.reshape(B * 2, nbins, T), n_fft, hop, window=win, center=True, length=L).view(B, 2, L)

    # Verify teacher autocast precision (fp16 -> bf16 -> fp32 fallback for ROCm safety)
    xs = torch.from_numpy(np.stack([corpus.crop(r, chunk, rnd) for r in corpus.val[:2]])).to(dev)
    with torch.no_grad():
        t32 = teacher.core(spec(xs)).float()
    teacher_dtype = None
    for dt in (torch.float16, torch.bfloat16, None):
        with torch.no_grad():
            if dt is not None:
                with torch.amp.autocast("cuda", dtype=dt):
                    td = teacher.core(spec(xs)).float()
            else:
                td = t32
        snr_chk = 99.9 if dt is None else 10 * torch.log10(t32.pow(2).sum() / (t32 - td).pow(2).sum().clamp_min(1e-12)).item()
        print(f"teacher precision check {dt}: SNR {snr_chk:.1f} dB", flush=True)
        if snr_chk > 30.0:
            teacher_dtype = dt
            break

    @torch.no_grad()
    def teach(x: torch.Tensor) -> torch.Tensor:
        if teacher_dtype is not None:
            with torch.amp.autocast("cuda", dtype=teacher_dtype):
                return teacher.core(spec(x)).float()
        return teacher.core(spec(x)).float()

    log_f = open(os.path.join(a.out, "log.jsonl"), "a")

    def log(r: dict):
        line = json.dumps(r)
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log({
        "init": a.init, "K": K, "bs": a.bs, "lr": a.lr, "hours": a.hours, "max_steps": a.max_steps,
        "teacher_dtype": str(teacher_dtype), "train_excerpts": len(corpus.train),
        "gpu": torch.cuda.get_device_name(0),
    })

    vx = torch.from_numpy(np.stack([corpus.crop(r, chunk, random.Random(i), start=40000) for i, r in enumerate(corpus.val)]))

    def evaluate(step: int):
        r = {"step": step, "h": round((time.time() - t0) / 3600, 3)}
        with torch.no_grad():
            num = den = 0.0
            for i in range(0, len(vx), 4):
                x = vx[i : i + 4].to(dev)
                tg = wav(teach(x)[:, :, :K], x.shape[-1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    es = wav(ema.core(spec(x)[:, :, :K]), x.shape[-1])
                num += tg.pow(2).sum().item()
                den += (tg - es).pow(2).sum().item()
            r["val_vs_teacher"] = round(10 * math.log10(num / max(den, 1e-12)), 3)
        if a.eval_dir:
            for s in ("musdb30", "cc30"):
                r[s + "_10"] = round(eval_set(ema, a.eval_dir, s, dev, max_clips=10), 3)
        log(r)

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    t0 = time.time()
    evaluate(0)
    t0 = time.time()
    step, losses = 0, []

    while step < a.max_steps:
        frac_t = (time.time() - t0) / 3600.0 / a.hours
        frac_s = step / float(a.max_steps)
        frac = max(frac_t, frac_s)
        if frac >= 1.0:
            break
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr

        xb = []
        for _ in range(a.bs):
            x = corpus.crop(rnd.choice(corpus.train), chunk, rnd)
            if rnd.random() < 0.5:
                x = x[::-1]
            x = x * (-1 if rnd.random() < 0.5 else 1) * 10 ** (rnd.uniform(-8, 4) / 20)
            xb.append(np.ascontiguousarray(x))
        x = torch.from_numpy(np.stack(xb)).to(dev)

        rm = [i for i in range(a.bs) if rnd.random() < a.p_remix]
        if rm:
            partner = torch.from_numpy(np.stack([corpus.crop(rnd.choice(corpus.train), chunk, rnd) for _ in rm])).to(dev)
            both = torch.cat([x[rm], partner])
            v = wav(teach(both), chunk)
            va, vb = v[: len(rm)], v[len(rm) :]
            g = torch.tensor([10 ** (rnd.uniform(-6, 6) / 20) for _ in rm], device=dev)[:, None, None]
            x[rm] = va * g + (partner - vb)
            x = x.clamp(-1.5, 1.5)

        sp = spec(x)
        tgt = wav(teach(x)[:, :, :K], chunk)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            est = student.core(sp[:, :, :K])
        loss = (wav(est, chunk) - tgt).abs().mean() * 100

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        opt.step()

        with torch.no_grad():
            d = min(0.999, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), student.parameters()):
                pe.lerp_(pm, 1 - d)

        losses.append(loss.item())
        step += 1

        if step % 200 == 0:
            log({
                "step": step,
                "loss": round(float(np.mean(losses)), 5),
                "gn": round(float(gn), 3),
                "lr": round(lr, 8),
                "s_per_step": round((time.time() - t0) / step, 3),
                "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            })
            losses = []

        if step % a.eval_every == 0:
            corpus.reload()
            log({"step": step, "train_excerpts": len(corpus.train)})
            evaluate(step)
            torch.save({"ema": ema.state_dict(), "step": step}, os.path.join(a.out, "latest_ema.pt"))
            write_back_onnx(src, ema.net, mp, os.path.join(a.out, "latest.onnx"))

    evaluate(step)
    torch.save({"ema": ema.state_dict(), "step": step}, os.path.join(a.out, "latest_ema.pt"))
    out_onnx = os.path.join(a.out, "core.onnx")
    write_back_onnx(src, ema.net, mp, out_onnx)

    final_rec = {"done": True, "steps": step, "h": round((time.time() - t0) / 3600, 3), "onnx": out_onnx}
    if a.eval_full_end and a.eval_dir:
        for s in ("musdb30", "cc30", "splice30"):
            val = eval_set(ema, a.eval_dir, s, dev, max_clips=None)
            if not math.isnan(val):
                final_rec[s] = round(val, 3)
        if "musdb30" in final_rec and "cc30" in final_rec:
            final_rec["pub"] = round((final_rec["musdb30"] + final_rec["cc30"]) / 2.0, 3)
        if all(k in final_rec for k in ("musdb30", "cc30", "splice30")):
            final_rec["Q3"] = round((final_rec["musdb30"] + final_rec["cc30"] + final_rec["splice30"]) / 3.0, 3)
    log(final_rec)


if __name__ == "__main__":
    main()
