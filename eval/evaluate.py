"""Score Dichroic models (either family) on eval sets: mean uSDR of the vocals, in dB.

    uv run eval/evaluate.py <model.onnx> [<model.onnx> ...] --sets data/sets/musdb30,data/sets/cc30 [--out results/quality.jsonl]

A set is a directory of <clip>/mixture.flac + vocals.flac (eval/make_sets.py builds musdb30 and cc30; eval/fetch_musdb.py's
output, full MUSDB18-HQ test tracks, works as is). Each mixture is split into the model's chunks with no overlap (the
same chunking the speed numbers assume), separated with ONNX Runtime on the CPU in fp32, and scored per clip with
global SDR over both channels (the MDX challenge's "uSDR"); a set's score is the mean over its clips. `pub` in
results/models.json is the mean of the musdb30 and cc30 scores.

The model's family comes from its input shape:
  [1, 4, dim_f, 512]  Voc_FT family:   STFT n_fft 7680, hop 1024, 11.9 s chunks, output scaled by 1.021
  [1, 4, dim_f, 336]  HTDemucs family: STFT n_fft 4096, hop 1024, 7.8 s chunks
Both take the lowest dim_f bins as 4 channels (left real, left imag, right real, right imag) and return the vocals'
spectrogram in the same layout.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vocft_core import demix, sdr  # noqa: E402

FAMILIES = {512: dict(family="Voc_FT", n_fft=7680, gain=1.021), 336: dict(family="HTDemucs", n_fft=4096, gain=1.0)}
HOP = 1024


class Separator:
    def __init__(self, path, threads=4):
        dims = [d.dim_value for d in onnx.load(path, load_external_data=False).graph.input[0].type.tensor_type.shape.dim]
        self.dim_f, self.dim_t = dims[2], dims[3]
        f = FAMILIES[self.dim_t]
        self.family, self.n_fft, self.gain = f["family"], f["n_fft"], f["gain"]
        self.chunk = HOP * (self.dim_t - 1)
        self.win = torch.hann_window(self.n_fft, periodic=True)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, parts):
        out = []
        for p in parts:
            z = torch.stft(torch.from_numpy(p), self.n_fft, HOP, window=self.win, center=True, return_complex=True)
            z = z[:, : self.dim_f]
            spec = torch.stack([z.real, z.imag], 1).reshape(1, 4, self.dim_f, -1).numpy()
            y = torch.from_numpy(self.sess.run(None, {self.inp: spec})[0]).view(2, 2, self.dim_f, -1)
            c = F.pad(torch.complex(y[:, 0], y[:, 1]), (0, 0, 0, self.n_fft // 2 + 1 - self.dim_f))
            w = torch.istft(c, self.n_fft, HOP, window=self.win, center=True, length=self.chunk)
            out.append((w * self.gain).numpy())
        return out


def score_set(sep, setdir):
    per = {}
    for c in sorted(os.listdir(setdir)):
        mp, vp = os.path.join(setdir, c, "mixture.flac"), os.path.join(setdir, c, "vocals.flac")
        if not (os.path.exists(mp) and os.path.exists(vp)):
            continue
        x, _ = sf.read(mp, dtype="float32", always_2d=True)
        y, _ = sf.read(vp, dtype="float32", always_2d=True)
        per[c] = round(sdr(y.T, demix(np.ascontiguousarray(x.T), sep.chunk, 1.0, sep)), 3)
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--sets", required=True, help="comma-separated set directories")
    ap.add_argument("--name", action="append", default=[], help="name per model (default: its folder)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="", help="append one JSON line per model here")
    a = ap.parse_args()
    for i, path in enumerate(a.models):
        t0 = time.time()
        sep = Separator(path, a.threads)
        rec = {"name": a.name[i] if i < len(a.name) else os.path.basename(os.path.dirname(os.path.abspath(path))),
               "model": os.path.relpath(path), "family": sep.family, "dim_f": sep.dim_f}
        for s in a.sets.split(","):
            per = score_set(sep, s)
            key = os.path.basename(os.path.normpath(s))
            rec[key] = round(float(np.mean(list(per.values()))), 3)
            rec[key + "_n"] = len(per)
            rec[key + "_clips"] = per
        if "musdb30" in rec and "cc30" in rec:
            rec["pub"] = round((rec["musdb30"] + rec["cc30"]) / 2, 3)
        rec["sec"] = round(time.time() - t0, 1)
        print(json.dumps({k: v for k, v in rec.items() if not k.endswith("_clips")}), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
