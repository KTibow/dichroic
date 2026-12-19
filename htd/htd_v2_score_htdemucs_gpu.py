"""Score Meta's official HTDemucs (`htdemucs`, single model 955717e8) on musdb30 + win_a + win_b on GPU.

Runs with no overlap (overlap=0.0, shifts=0, split=True) matching eval/evaluate.py, and writes per-clip SDRs
so HTDemucs can be compared directly with and without PR_-_Happy_Daze across all 3 windows!
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

OUTLIER_SONG = "PR_-_Happy_Daze"


def sdr(ref: np.ndarray, est: np.ndarray) -> float:
    return float(10.0 * np.log10((np.sum(ref * ref) + 1e-10) / (np.sum((ref - est) ** 2) + 1e-10)))


def main():
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    data_root = sys.argv[1] if len(sys.argv) > 1 else "/root/work/data"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/root/work/runs/htdemucs_eval.json"
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    bag = get_model("htdemucs")
    model = bag.models[0].to(dev).eval()
    voc_idx = model.sources.index("vocals")
    chunk = int(round(model.segment * model.samplerate))
    print(f"[HTDemucs] Loaded on {dev}, sources={model.sources}, voc_idx={voc_idx}, segment={model.segment}s ({chunk} samples)", flush=True)

    def score_set(set_dir: str) -> dict[str, float]:
        per = {}
        for c in sorted(os.listdir(set_dir)):
            mp = os.path.join(set_dir, c, "mixture.flac")
            vp = os.path.join(set_dir, c, "vocals.flac")
            if not (os.path.exists(mp) and os.path.exists(vp)):
                continue
            x, _ = sf.read(mp, dtype="float32", always_2d=True)
            y, _ = sf.read(vp, dtype="float32", always_2d=True)
            mix = torch.from_numpy(np.ascontiguousarray(x.T)).unsqueeze(0).to(dev)
            # Chunk with NO overlap (exact match to eval/evaluate.py demix)
            T = mix.shape[-1]
            est_chunks = []
            with torch.no_grad():
                for s in range(0, T, chunk):
                    part = mix[..., s : s + chunk]
                    orig = part.shape[-1]
                    if orig < chunk:
                        part = torch.nn.functional.pad(part, (0, chunk - orig))
                    out = apply_model(model, part, shifts=0, split=False, overlap=0.0, progress=False)
                    est_chunks.append(out[0, voc_idx, :, :orig].cpu().numpy())
            est = np.concatenate(est_chunks, axis=-1)
            per[c] = round(sdr(y.T, est), 4)
        return per

    res = {"name": "HTDemucs", "kind": "reference", "segment_s": float(model.segment), "chunk": chunk}
    for tag, dname in (("musdb30", "musdb30"), ("win_a", "musdb30_win_a"), ("win_b", "musdb30_win_b")):
        clips = score_set(os.path.join(data_root, dname))
        m50 = round(float(np.mean(list(clips.values()))), 4)
        m49 = round(float(np.mean([v for k, v in clips.items() if k != OUTLIER_SONG])), 4)
        if tag == "musdb30":
            res["musdb30"] = m50
            res["musdb30_49"] = m49
            res["musdb30_clips"] = clips
        else:
            res[f"{tag}_50"] = m50
            res[f"{tag}_49"] = m49
            res[f"{tag}_clips"] = clips
        print(f"[HTDemucs] {tag:8s}: 50={m50:.4f}, 49={m49:.4f}, hd={clips[OUTLIER_SONG]:+.2f}", flush=True)

    res["musdb30_3win_50"] = round((res["musdb30"] + res["win_a_50"] + res["win_b_50"]) / 3.0, 4)
    res["musdb30_3win_49"] = round((res["musdb30_49"] + res["win_a_49"] + res["win_b_49"]) / 3.0, 4)
    res["sec"] = round(time.time() - t0, 1)
    json.dump(res, open(out_path, "w"), indent=2)
    print(f"[HTDemucs] DONE in {res['sec']}s -> 3win50={res['musdb30_3win_50']:.4f} 3win49={res['musdb30_3win_49']:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
