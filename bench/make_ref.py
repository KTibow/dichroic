"""Reference input/output for the browser benchmarks: the loudest chunk of a song, as the model's spectrogram input,
and the fp32 ONNX Runtime output for it. Loud on purpose: it's where fp16 overflows show up.

    python bench/make_ref.py <model.onnx> <song.flac> <out prefix>     -> <prefix>.in.f32, <prefix>.out.f32 (NCHW)
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
from evaluate import HOP, Separator  # noqa: E402

model, song, prefix = sys.argv[1:4]
sep = Separator(model, threads=4)
w = sf.read(song, dtype="float32", always_2d=True)[0].T.copy()
c = sep.chunk
s = max(range(0, w.shape[1] - c + 1, c), key=lambda s: float((w[:, s:s + c] ** 2).mean()))
z = torch.stft(torch.from_numpy(w[:, s:s + c]), sep.n_fft, HOP, window=sep.win, center=True, return_complex=True)[:, : sep.dim_f]
x = torch.stack([z.real, z.imag], 1).reshape(1, 4, sep.dim_f, -1).numpy().astype(np.float32)
y = sep.sess.run(None, {sep.inp: x})[0].astype(np.float32)
os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
x.tofile(prefix + ".in.f32")
y.tofile(prefix + ".out.f32")
print(prefix, list(x.shape), f"chunk at {s / 44100:.1f} s")
