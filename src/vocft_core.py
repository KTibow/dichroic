"""Self-contained utilities: Voc_FT ONNX wrapper, chunked overlap-add demix, and uSDR."""
import hashlib
import os

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper

EPS = 1e-10


def sdr(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(ref.shape[-1], est.shape[-1])
    ref, est = ref[:, :n].astype(np.float64), est[:, :n].astype(np.float64)
    return float(10 * np.log10((np.sum(ref ** 2) + EPS) / (np.sum((ref - est) ** 2) + EPS)))


def plan(n_samples: int, chunk: int, overlap: float):
    step = max(1, int(chunk / overlap))
    border = chunk - step
    pad = border if border > 0 and n_samples > 2 * border else 0
    total = n_samples + 2 * pad
    starts = []
    i = 0
    while i < total:
        starts.append(i)
        if i + chunk >= total:
            break
        i += step
    return starts, pad, total


def _part(x: np.ndarray, i: int, chunk: int):
    part = x[:, i:i + chunk]
    n = part.shape[-1]
    if n < chunk:
        part = np.pad(part, ((0, 0), (0, chunk - n)), mode="reflect" if n > chunk // 2 + 1 else "constant")
    return np.ascontiguousarray(part), n


def demix(x: np.ndarray, chunk: int, overlap: float, run_all) -> np.ndarray:
    """run_all(parts) -> vocals for each part, in order. Returns vocals [2, T]."""
    T0 = x.shape[-1]
    starts, pad, total = plan(T0, chunk, overlap)
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    fade = chunk // 10
    win = np.ones(chunk, np.float32)
    if fade:
        win[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
        win[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
    parts = [_part(x, i, chunk) for i in starts]
    out = np.zeros_like(x)
    cnt = np.zeros(total, np.float32)
    for k, (i, y) in enumerate(zip(starts, run_all([p for p, _ in parts]))):
        n = parts[k][1]
        w = win.copy()
        if i == 0:
            w[:fade] = 1
        if i + chunk >= total:
            w[-fade:] = 1
        out[:, i:i + n] += y[:, :n] * w[:n]
        cnt[i:i + n] += w[:n]
    out /= np.maximum(cnt, 1e-8)
    return out[:, pad:pad + T0] if pad else out


class VocFtOnnxWrapper(nn.Module):
    """Wraps a cropped/pruned Voc_FT ONNX core converted via `onnx2torch`.
    Keeps BatchNorm running stats strictly frozen in `.eval()` mode to prevent eval-time blowups.
    Matches `vf/hosts.py` `Mdx` STFT/iSTFT math identically (`n_fft=7680, hop=1024, compensate=1.021`).
    """

    def __init__(
        self,
        onnx_path: str,
        n_fft: int = 7680,
        hop: int = 1024,
        dim_f: int = 2048,
        dim_t: int = 512,
        compensate: float = 1.021,
    ):
        super().__init__()
        from onnx2torch import convert

        self.onnx_path = onnx_path
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.dim_f = int(dim_f)
        self.dim_t = int(dim_t)
        self.compensate = float(compensate)
        self.chunk = self.hop * (self.dim_t - 1)

        m = onnx.load(onnx_path)
        for inp in m.graph.input:
            dims = inp.type.tensor_type.shape.dim
            if len(dims) == 4:
                if dims[2].dim_value:
                    self.dim_f = int(dims[2].dim_value)
                if dims[3].dim_value:
                    self.dim_t = int(dims[3].dim_value)
                    self.chunk = self.hop * (self.dim_t - 1)

        self.net = convert(m).eval()
        for mod in self.net.modules():
            for n in [
                n
                for n, b in mod._buffers.items()
                if b is not None and b.is_floating_point() and n not in ("running_mean", "running_var")
            ]:
                mod._parameters[n] = nn.Parameter(mod._buffers.pop(n))
        self.register_buffer("stft_window", torch.hann_window(self.n_fft, periodic=True), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        for mod in self.net.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.eval()
        return self

    def core(self, spec: torch.Tensor) -> torch.Tensor:
        return self.net(spec)

    def forward(self, raw_audio: torch.Tensor) -> torch.Tensor:
        B, S, L = raw_audio.shape
        with torch.amp.autocast(raw_audio.device.type, enabled=False):
            win = self.stft_window.to(raw_audio.device)
            z = torch.stft(raw_audio.float().reshape(B * S, L), self.n_fft, self.hop, window=win, center=True, return_complex=True)
            zf = z[:, : self.dim_f, :].view(B, S, self.dim_f, -1)
            spec = torch.stack([zf.real, zf.imag], dim=2).reshape(B, 4, self.dim_f, zf.shape[-1])
        out = self.net(spec).float()
        with torch.amp.autocast(raw_audio.device.type, enabled=False):
            yf = out.view(B, 2, 2, self.dim_f, -1)
            c = torch.complex(yf[:, :, 0], yf[:, :, 1])
            if self.dim_f < (self.n_fft // 2 + 1):
                c = F.pad(c, (0, 0, 0, (self.n_fft // 2 + 1) - self.dim_f))
            wav = torch.istft(c.reshape(B * 2, self.n_fft // 2 + 1, -1), self.n_fft, self.hop, window=win, center=True, length=L)
            return wav.view(B, 2, L) * self.compensate


def build_init_map(src_onnx_path: str) -> tuple[VocFtOnnxWrapper, dict[str, list[str]], list[str]]:
    ref = VocFtOnnxWrapper(src_onnx_path)
    inits = {i.name: numpy_helper.to_array(i) for i in onnx.load(src_onnx_path).graph.initializer}
    by_key = {}
    for n, a in inits.items():
        by_key.setdefault((a.shape, a.dtype.str, hashlib.md5(a.tobytes()).hexdigest()), []).append(n)
    mp, missing = {}, []
    for n, t in list(ref.net.named_parameters()) + list(ref.net.named_buffers()):
        a = t.detach().cpu().numpy()
        cands = by_key.get((a.shape, a.dtype.str, hashlib.md5(a.tobytes()).hexdigest()), [])
        if cands:
            mp[n] = [cands.pop(0)]
        elif isinstance(t, nn.Parameter):
            missing.append(n)
    return ref, mp, missing


def write_back_onnx(src_onnx_path: str, net: nn.Module, mp: dict[str, list[str]], out_onnx_path: str):
    model = onnx.load(src_onnx_path)
    sd = dict(net.named_parameters())
    sd.update(dict(net.named_buffers()))
    new = {}
    for n, names in mp.items():
        for iname in names:
            new[iname] = sd[n].detach().cpu().numpy()
    for i in model.graph.initializer:
        if i.name in new:
            i.CopyFrom(numpy_helper.from_array(new[i.name].astype(numpy_helper.to_array(i).dtype), i.name))
    os.makedirs(os.path.dirname(os.path.abspath(out_onnx_path)), exist_ok=True)
    onnx.save(model, out_onnx_path)
