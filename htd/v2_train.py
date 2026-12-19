"""HTD v2 controlled distillation trainer (extends htd/ablation_train.py).

Adds:
  - Optional step-N screening against a matched live-GN control arm on 49 clean songs
    (--screen_step, --screen_ctrl_dir, --screen_thresh).
  - Optional final evaluation on extra prespecified windows (--extra_eval_dirs win_a:path,win_b:path)
    in exact fp32 matching eval/evaluate.py.
  - Logs both 50-clip musdb30 and 49-clip clean diagnostic (excluding PR_-_Happy_Daze) at every eval.
  - Saves intermediate checkpoint at --save_ckpt_every if requested.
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
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from htd.arch import HtdConfig, SpectralHTDemucsVoc, export_onnx
from src.vocft_core import VocFtOnnxWrapper, demix, sdr

OUTLIER_SONG = "PR_-_Happy_Daze"


class MultiResSTFTLoss(nn.Module):
    def __init__(self, ffts=(512, 1024, 2048), max_hz: float = 22050.0, sr: int = 44100):
        super().__init__()
        self.ffts = ffts
        self.max_hz = max_hz
        self.sr = sr
        for n in ffts:
            self.register_buffer(f"win_{n}", torch.hann_window(n))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B, C, L = pred.shape
        p = pred.float().reshape(B * C, L)
        t = target.float().reshape(B * C, L)
        loss = 0.0
        for n in self.ffts:
            win = getattr(self, f"win_{n}")
            kp = max(1, min(n // 2 + 1, int(n * self.max_hz / self.sr)))
            sp = torch.stft(p, n, n // 4, window=win, return_complex=True)[:, :kp, :].abs()
            st = torch.stft(t, n, n // 4, window=win, return_complex=True)[:, :kp, :].abs()
            loss = loss + F.l1_loss(sp, st) / (st.mean() + 1e-4)
        return loss / len(self.ffts)


def bandlimit_wav(wav: torch.Tensor, dim_f: int, win: torch.Tensor, n_fft: int = 4096, hop: int = 1024) -> torch.Tensor:
    B, C, L = wav.shape
    z = torch.stft(wav.float().reshape(B * C, L), n_fft, hop, window=win, center=True, return_complex=True)
    if dim_f < z.shape[1]:
        z[:, dim_f:, :] = 0
    return torch.istft(z, n_fft, hop, window=win, center=True, length=L).view(B, C, L)


def sample_batch(shards: list[np.ndarray], bs: int, L: int, rng: random.Random, p_remix: float = 0.35) -> torch.Tensor:
    out = np.empty((bs, 2, L), dtype=np.float32)
    n_shards = len(shards)
    for b in range(bs):
        sh = shards[rng.randrange(n_shards)]
        i = rng.randrange(sh.shape[0])
        s0 = rng.randrange(0, sh.shape[2] - L + 1)
        x = sh[i, :, s0 : s0 + L].astype(np.float32) * (1.0 / 32768.0)
        if rng.random() < 0.5:
            x = x[::-1].copy()
        if rng.random() < p_remix:
            sh2 = shards[rng.randrange(n_shards)]
            j = rng.randrange(sh2.shape[0])
            s1 = rng.randrange(0, sh2.shape[2] - L + 1)
            x2 = sh2[j, :, s1 : s1 + L].astype(np.float32) * (1.0 / 32768.0)
            g = rng.uniform(0.25, 0.75)
            x = g * x + (1.0 - g) * x2
        gain = 10.0 ** (rng.uniform(-6.0, 3.0) / 20.0)
        out[b] = x * gain
    return torch.from_numpy(out)


def load_clip_set(set_dir: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    clips = []
    for c in sorted(os.listdir(set_dir)):
        mp = os.path.join(set_dir, c, "mixture.flac")
        vp = os.path.join(set_dir, c, "vocals.flac")
        if os.path.exists(mp) and os.path.exists(vp):
            x, _ = sf.read(mp, dtype="float32", always_2d=True)
            y, _ = sf.read(vp, dtype="float32", always_2d=True)
            clips.append((c, np.ascontiguousarray(x.T), np.ascontiguousarray(y.T)))
    return clips


def mean49(per_clip: dict[str, float]) -> float:
    vals = [v for k, v in per_clip.items() if k != OUTLIER_SONG]
    return round(float(np.mean(vals)), 4)


@torch.no_grad()
def eval_clip_set_fp32(
    model: SpectralHTDemucsVoc,
    clips: list[tuple[str, np.ndarray, np.ndarray]],
    device: str,
    eval_bs: int = 4,
) -> tuple[float, float, dict[str, float]]:
    model.eval()
    chunk = model.chunk

    def run_all(parts: list[np.ndarray]) -> list[np.ndarray]:
        outs = []
        for j in range(0, len(parts), eval_bs):
            batch = torch.from_numpy(np.stack(parts[j : j + eval_bs])).to(device, dtype=torch.float32)
            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=False):
                y = model(batch)
            outs.extend(list(y.float().cpu().numpy()))
        return outs

    per_clip = {}
    for name, mix, voc in clips:
        est = demix(mix, chunk, 1.0, run_all)
        per_clip[name] = round(float(sdr(voc, est)), 4)

    m50 = round(float(np.mean(list(per_clip.values()))), 4)
    m49 = mean49(per_clip)
    model.train()
    return m50, m49, per_clip


@torch.no_grad()
def eval_musdb30_fp32(
    model: SpectralHTDemucsVoc,
    musdb_clips: list[tuple[str, np.ndarray, np.ndarray]],
    device: str,
    eval_bs: int = 4,
    val_clips: list[np.ndarray] | None = None,
    teacher: VocFtOnnxWrapper | None = None,
) -> dict:
    m50, m49, per_clip = eval_clip_set_fp32(model, musdb_clips, device, eval_bs=eval_bs)
    res = {
        "musdb30": m50,
        "musdb30_49": m49,
        "musdb30_n": len(per_clip),
        "musdb30_clips": per_clip,
    }

    if val_clips and teacher is not None:
        model.eval()
        chunk = model.chunk
        v_sdrs = []
        L_t = teacher.chunk
        for x in val_clips:
            xt = torch.from_numpy(x).unsqueeze(0).to(device, dtype=torch.float32)
            xt_pad = F.pad(xt, (0, L_t - xt.shape[-1])) if xt.shape[-1] < L_t else xt[:, :, :L_t]
            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=False):
                yt = teacher(xt_pad)[:, :, :chunk].float()
                ys = model(xt[:, :, :chunk]).float()
            v_sdrs.append(sdr(yt[0, :, 4096:-4096].cpu().numpy(), ys[0, :, 4096:-4096].cpu().numpy()))
        res["val_vs_vft"] = round(float(np.mean(v_sdrs)), 4)
        model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stage", default="v2")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--init", required=True, help="Starting .pt state_dict or direct:<htdemucs.th>")
    ap.add_argument("--teacher", required=True, help="Voc_FT_litert core ONNX path")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--musdb_dir", required=True)
    ap.add_argument("--extra_eval_dirs", default="", help="Comma-separated tag:dir pairs evaluated at final step")
    ap.add_argument("--val_dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_min_ratio", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=440)
    ap.add_argument("--p_remix", type=float, default=0.35)
    ap.add_argument("--eval_every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--screen_step", type=int, default=0)
    ap.add_argument("--screen_ctrl_dir", default="", help="Matched live-GN control out dir for screening (empty if this IS control)")
    ap.add_argument("--screen_thresh", type=float, default=0.25)
    ap.add_argument("--bench_steps", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    data_rng = random.Random(a.seed)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg_dict = json.load(open(a.cfg)) if os.path.exists(a.cfg) else json.loads(a.cfg)
    cfg = HtdConfig.from_dict(cfg_dict)
    student = SpectralHTDemucsVoc(cfg).to(dev)
    if a.init.startswith("direct:"):
        student.load_from_htdemucs_ckpt(a.init[len("direct:"):])
        student = student.to(dev)
    else:
        sd = torch.load(a.init, map_location=dev, weights_only=False)
        student.load_state_dict(sd.get("ema", sd.get("model", sd)), strict=True)
    ema = copy.deepcopy(student).eval()

    teacher = VocFtOnnxWrapper(a.teacher).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    tmp_files = glob.glob(os.path.join(a.corpus, "*.tmp.npy")) + glob.glob(os.path.join(a.corpus, "*.writing.npy"))
    assert not tmp_files, f"Corpus incomplete (found {len(tmp_files)} temp files)!"
    shard_paths = sorted(glob.glob(os.path.join(a.corpus, "shard_*.npy")))
    assert len(shard_paths) > 0, f"No shard_*.npy found in {a.corpus}"
    shards = [np.load(p, mmap_mode="r") for p in shard_paths]
    total_excerpts = sum(s.shape[0] for s in shards)
    print(f"[{a.name}] Loaded {len(shards)} shards ({total_excerpts} excerpts), seed={a.seed}, bs={a.bs}, steps={a.max_steps}, lr={a.lr}", flush=True)

    L = student.chunk
    L_t = teacher.chunk
    max_hz = cfg.dim_f * (44100.0 / 4096.0)
    stft_loss_fn = MultiResSTFTLoss(max_hz=max_hz).to(dev)
    bl_win = torch.hann_window(4096, periodic=True, device=dev)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=1e-4)

    if a.bench_steps > 0:
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_warm = 5
        for s_idx in range(n_warm + a.bench_steps):
            if s_idx == n_warm:
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            wav = sample_batch(shards, a.bs, max(L, L_t), data_rng, p_remix=a.p_remix).to(dev)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tgt_full = teacher(wav[:, :, :L_t])[:, :, :L].float()
                tgt = bandlimit_wav(tgt_full, cfg.dim_f, bl_win)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = student(wav[:, :, :L])
                loss = F.l1_loss(pred.float(), tgt) + 0.1 * stft_loss_fn(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, ps in zip(ema.parameters(), student.parameters()):
                    pe.mul_(0.999).add_(ps, alpha=0.001)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ms_step = dt / a.bench_steps * 1000.0
        spm = a.bench_steps / dt * 60.0
        vram = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0
        out_b = {"name": a.name, "bs": a.bs, "ms_per_step": round(ms_step, 2), "steps_per_min": round(spm, 1), "peak_vram_gb": round(vram, 2)}
        print("BENCH:", json.dumps(out_b), flush=True)
        return

    musdb_clips = load_clip_set(a.musdb_dir)
    assert len(musdb_clips) == 50, f"Expected 50 musdb30 clips, found {len(musdb_clips)} in {a.musdb_dir}"
    val_clips = [np.load(p) for p in sorted(glob.glob(os.path.join(a.val_dir, "clip_*.npy")))] if (a.val_dir and os.path.isdir(a.val_dir)) else []

    log_f = open(os.path.join(a.out, "log.jsonl"), "w")
    eval_f = open(os.path.join(a.out, "eval_history.jsonl"), "w")
    t_start = time.time()

    # Step 0 baseline eval
    ev0 = eval_musdb30_fp32(ema, musdb_clips, dev, eval_bs=4, val_clips=val_clips, teacher=teacher)
    ev0.update({"name": a.name, "stage": a.stage, "seed": a.seed, "step": 0, "min": 0.0})
    eval_f.write(json.dumps(ev0) + "\n"); eval_f.flush()
    log_f.write(json.dumps({k: v for k, v in ev0.items() if k != "musdb30_clips"}) + "\n"); log_f.flush()
    print(f"[{a.name}] step=0 musdb30={ev0['musdb30']:.4f} (49={ev0['musdb30_49']:.4f}) val_vs_vft={ev0.get('val_vs_vft')}", flush=True)

    screened_out = False
    screen_info = None
    final_step = a.max_steps

    for step in range(a.max_steps):
        if step < a.warmup:
            lr = a.lr * (step + 1) / max(1, a.warmup)
        else:
            prog = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
            lr = a.lr * (a.lr_min_ratio + (1.0 - a.lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        wav = sample_batch(shards, a.bs, max(L, L_t), data_rng, p_remix=a.p_remix).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tgt_full = teacher(wav[:, :, :L_t])[:, :, :L].float()
            tgt = bandlimit_wav(tgt_full, cfg.dim_f, bl_win)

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

        done_step = step + 1
        if done_step % 200 == 0:
            rec = {
                "step": done_step,
                "loss": round(float(loss), 5),
                "l1": round(float(loss_l1), 5),
                "lr": round(lr, 7),
                "min": round((time.time() - t_start) / 60.0, 2),
            }
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()

        need_eval = (done_step % a.eval_every == 0 and done_step < a.max_steps) or (a.screen_step > 0 and done_step == a.screen_step)
        if need_eval:
            ev = eval_musdb30_fp32(ema, musdb_clips, dev, eval_bs=4, val_clips=val_clips, teacher=teacher)
            ev.update({"name": a.name, "stage": a.stage, "seed": a.seed, "step": done_step, "min": round((time.time() - t_start) / 60.0, 2)})
            eval_f.write(json.dumps(ev) + "\n"); eval_f.flush()
            log_f.write(json.dumps({k: v for k, v in ev.items() if k != "musdb30_clips"}) + "\n"); log_f.flush()
            print(f"[{a.name}] step={done_step} musdb30={ev['musdb30']:.4f} (49={ev['musdb30_49']:.4f}) val_vs_vft={ev.get('val_vs_vft')} ({ev['min']}m)", flush=True)

            if a.screen_step > 0 and done_step == a.screen_step:
                sc_rec = {"name": a.name, "step": done_step, "musdb30": ev["musdb30"], "musdb30_49": ev["musdb30_49"]}
                sc_tmp = os.path.join(a.out, f"screen_{done_step}.json.tmp")
                sc_dst = os.path.join(a.out, f"screen_{done_step}.json")
                json.dump(sc_rec, open(sc_tmp, "w"), indent=2)
                os.replace(sc_tmp, sc_dst)

                if a.screen_ctrl_dir:
                    ctrl_sc_p = os.path.join(a.screen_ctrl_dir, f"screen_{done_step}.json")
                    t_w = time.time()
                    while not os.path.exists(ctrl_sc_p) and (time.time() - t_w) < 600:
                        time.sleep(3)
                    if os.path.exists(ctrl_sc_p):
                        ctrl_sc = json.load(open(ctrl_sc_p))
                        gap49 = round(ctrl_sc["musdb30_49"] - ev["musdb30_49"], 4)
                        screen_info = {
                            "step": done_step,
                            "arm_49": ev["musdb30_49"],
                            "ctrl_49": ctrl_sc["musdb30_49"],
                            "gap_49": gap49,
                            "thresh": a.screen_thresh,
                            "passed": gap49 <= a.screen_thresh,
                        }
                        if gap49 > a.screen_thresh:
                            screened_out = True
                            final_step = done_step
                            print(f"[{a.name}] SCREENED_OUT at step {done_step}: gap_49={gap49:+.4f} > {a.screen_thresh} (arm={ev['musdb30_49']:.4f} vs ctrl={ctrl_sc['musdb30_49']:.4f})", flush=True)
                            break
                        else:
                            print(f"[{a.name}] SCREEN_PASSED at step {done_step}: gap_49={gap49:+.4f} <= {a.screen_thresh} (arm={ev['musdb30_49']:.4f} vs ctrl={ctrl_sc['musdb30_49']:.4f})", flush=True)
                    else:
                        print(f"[{a.name}] WARNING: timed out waiting for {ctrl_sc_p}; continuing.", flush=True)

    # Final full eval + extra windows + save weights + export ONNX
    ev_final = eval_musdb30_fp32(ema, musdb_clips, dev, eval_bs=4, val_clips=val_clips, teacher=teacher)
    extra_scores = {}
    if a.extra_eval_dirs:
        for item in a.extra_eval_dirs.split(","):
            item = item.strip()
            if not item:
                continue
            tag, dpath = item.split(":", 1)
            if os.path.isdir(dpath):
                eclips = load_clip_set(dpath)
                m50, m49, pmap = eval_clip_set_fp32(ema, eclips, dev, eval_bs=4)
                extra_scores[tag] = {"mean_50": m50, "mean_49": m49, "clips": pmap}
                print(f"[{a.name}] extra {tag}: 50={m50:.4f}, 49={m49:.4f}", flush=True)

    ev_final.update({
        "name": a.name,
        "stage": a.stage,
        "seed": a.seed,
        "step": final_step,
        "max_steps": a.max_steps,
        "screened_out": screened_out,
        "screen_info": screen_info,
        "final": True,
        "min": round((time.time() - t_start) / 60.0, 2),
        "bs": a.bs,
        "lr": a.lr,
        "lr_min_ratio": a.lr_min_ratio,
        "warmup": a.warmup,
        "cfg": cfg.to_dict(),
        "total_excerpts": total_excerpts,
        "n_shards": len(shards),
    })
    for tag, es in extra_scores.items():
        ev_final[f"{tag}_50"] = es["mean_50"]
        ev_final[f"{tag}_49"] = es["mean_49"]
        ev_final[f"{tag}_clips"] = es["clips"]
    if "win_a" in extra_scores and "win_b" in extra_scores:
        ev_final["musdb30_3win_50"] = round((ev_final["musdb30"] + extra_scores["win_a"]["mean_50"] + extra_scores["win_b"]["mean_50"]) / 3.0, 4)
        ev_final["musdb30_3win_49"] = round((ev_final["musdb30_49"] + extra_scores["win_a"]["mean_49"] + extra_scores["win_b"]["mean_49"]) / 3.0, 4)

    eval_f.write(json.dumps(ev_final) + "\n"); eval_f.flush(); eval_f.close()
    log_f.write(json.dumps({k: v for k, v in ev_final.items() if not k.endswith("_clips")}) + "\n"); log_f.flush(); log_f.close()

    torch.save(
        {
            "name": a.name,
            "stage": a.stage,
            "seed": a.seed,
            "step": final_step,
            "cfg": cfg.to_dict(),
            "ema": ema.cpu().state_dict(),
            "musdb30": ev_final["musdb30"],
            "musdb30_49": ev_final["musdb30_49"],
            "musdb30_clips": ev_final["musdb30_clips"],
        },
        os.path.join(a.out, "final_ema.pt"),
    )
    export_onnx(ema.cpu(), os.path.join(a.out, "core.onnx"), fold_gn=True)
    with open(os.path.join(a.out, "summary.json"), "w") as sf_out:
        json.dump(ev_final, sf_out, indent=2)
    with open(os.path.join(a.out, "DONE"), "w") as df:
        df.write(f"done step={final_step} musdb30={ev_final['musdb30']} screened_out={screened_out}\n")
    print(f"[{a.name}] DONE step={final_step} musdb30={ev_final['musdb30']:.4f} (49={ev_final['musdb30_49']:.4f}) 3win49={ev_final.get('musdb30_3win_49')} ({ev_final['min']}m)", flush=True)


if __name__ == "__main__":
    main()
