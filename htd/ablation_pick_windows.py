"""Select two prespecified extra 30s windows (win_a, win_b) per MUSDB18-HQ test track BEFORE scoring.

Rule (matching eval/make_sets.py vocal activity definition):
  - act[t] = (e_1s[t] > 1e-3 * max(e_1s))
  - c[s]   = sum(act[s : s+30])
  - win_a: non-overlapping with official musdb30 s0 (|s - s0| >= 30), max c[s], tie-break max 30s vocal RMS, then earliest s.
  - win_b: non-overlapping with both s0 and win_a (|s - s0| >= 30 and |s - s_a| >= 30), same objective & tie-breaks.
  - If track is too short for 30s separation, relax separation to 15s (then 5s).
Streams one track at a time (<100 MB RAM).
"""
from __future__ import annotations

import os
import numpy as np
import soundfile as sf

ROOT = "/home/kendell/Code/dichroic"
MUSDB = os.path.join(ROOT, "data", "musdb")
TSV_IN = os.path.join(ROOT, "eval", "musdb30.tsv")
TSV_OUT = os.path.join(ROOT, "results", "ablation", "musdb30_extra_windows.tsv")
WIN = 30


def pick_one(c: np.ndarray, rms30: np.ndarray, forbidden: list[int]) -> tuple[int, int]:
    n = len(c)
    min_act = min(5, int(c.max()))
    for sep in (30, 15, 10, 5, 1):
        valid = [s for s in range(n) if c[s] >= min_act and all(abs(s - f) >= sep for f in forbidden)]
        if valid:
            best = max(valid, key=lambda s: (int(c[s]), float(rms30[s]), -s))
            return best, sep
    return 0, 0


def main():
    s0_map = {}
    with open(TSV_IN) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            s0_map[parts[0]] = int(parts[1])

    rows = []
    short_tracks = []
    quiet_windows = []
    for track in sorted(s0_map.keys()):
        s0 = s0_map[track]
        vp = os.path.join(MUSDB, track, "vocals.flac")
        mp = os.path.join(MUSDB, track, "mixture.flac")
        v, sr = sf.read(vp, dtype="float32", always_2d=True)
        m, _ = sf.read(mp, dtype="float32", always_2d=True)
        n_sec = len(v) // sr
        e_v = (v[: n_sec * sr] ** 2).reshape(n_sec, sr, 2).mean((1, 2))
        e_m = (m[: n_sec * sr] ** 2).reshape(n_sec, sr, 2).mean((1, 2))
        act = (e_v > e_v.max() * 1e-3).astype(int) if e_v.max() > 0 else np.zeros(n_sec, int)

        c = np.convolve(act, np.ones(WIN, int), "valid")
        rms30_v = np.sqrt(np.convolve(e_v, np.ones(WIN) / WIN, "valid") + 1e-12)
        rms30_m = np.sqrt(np.convolve(e_m, np.ones(WIN) / WIN, "valid") + 1e-12)

        sa, sep_a = pick_one(c, rms30_v, [s0])
        sb, sep_b = pick_one(c, rms30_v, [s0, sa])
        if sep_a < 30 or sep_b < 30:
            short_tracks.append((track, n_sec, s0, sa, sb, sep_a, sep_b))

        def stats(s):
            vmr = 20.0 * np.log10((rms30_v[s] + 1e-12) / (rms30_m[s] + 1e-12))
            return int(s), int(c[s]), round(float(rms30_v[s]), 5), round(float(vmr), 2)

        st0, sta, stb = stats(s0), stats(sa), stats(sb)
        if sta[3] < -15.0 or stb[3] < -15.0:
            quiet_windows.append((track, st0, sta, stb))
        rows.append((track, n_sec, st0, sta, stb, sep_a, sep_b))

    with open(TSV_OUT, "w") as f:
        f.write("# Prespecified extra 30s windows per MUSDB18-HQ test track (non-overlapping with musdb30 s0 where track length permits)\n")
        f.write("# track\tdur_s\ts0\tact0\tvmr0\tsa\tacta\tvoc_rmsa\tvmra\tsb\tactb\tvoc_rmsb\tvmrb\tsep_a\tsep_b\n")
        for track, dur, st0, sta, stb, sep_a, sep_b in rows:
            f.write(
                f"{track}\t{dur}\t{st0[0]}\t{st0[1]}\t{st0[3]:.2f}\t"
                f"{sta[0]}\t{sta[1]}\t{sta[2]:.5f}\t{sta[3]:.2f}\t"
                f"{stb[0]}\t{stb[1]}\t{stb[2]:.5f}\t{stb[3]:.2f}\t{sep_a}\t{sep_b}\n"
            )
    print(f"Wrote {len(rows)} tracks to {TSV_OUT}")
    print(f"Non-30s fallback tracks ({len(short_tracks)}):", short_tracks)
    print(f"Quiet windows (VMR < -15 dB, {len(quiet_windows)}):")
    for q in quiet_windows:
        print(" ", q)


if __name__ == "__main__":
    main()
