# Evaluation

Every Vocal SDR in this repo comes from `evaluate.py` on these sets. Each score is the mean, over a set's clips, of
the global SDR of the separated vocals against the true vocals, over both channels (the MDX challenge's "uSDR").
Models run with no chunk overlap, in fp32 ONNX Runtime on the CPU.

| Set | What | Rebuild |
|---|---|---|
| `musdb30` | One 30 s excerpt from each of the 50 MUSDB18-HQ test tracks: the window with the most vocal activity | `make_sets.py musdb30`; the cuts are pinned in [`musdb30.tsv`](musdb30.tsv) |
| `cc30` | 50 × 30 s clips: ccMixter a cappellas (CC BY / BY-NC / CC0) laid over MUSDB18-HQ test accompaniments. Vocals from outside MUSDB, for models that may have trained on it | `make_sets.py cc`; the takes, licenses and attribution are in [`ccmixter_takes.json`](ccmixter_takes.json) |

`pub`, the headline number in earlier versions of the README, was the mean of the two.

```sh
uv sync --extra eval
uv run eval/fetch_musdb.py data/musdb                        # the test split's mixtures and vocals, ~3.4 GB from Zenodo
uv run eval/make_sets.py musdb30 data/musdb data/sets/musdb30
uv run eval/make_sets.py cc data/musdb data/sets/cc30        # downloads the ccMixter takes
uv run eval/evaluate.py dist/Voc_FT_5x/model.onnx dist/HTD_11k_HQ/model.onnx --sets data/sets/musdb30,data/sets/cc30
```

`evaluate.py` works on any folder of `<clip>/mixture.flac` + `vocals.flac`, including the full MUSDB18-HQ test tracks
that `fetch_musdb.py` writes.

**Reproduction check.** The sets were first built in vocal-separation-bench (archived in
[music-research-archive](https://github.com/KTibow/music-research-archive)) and rebuilt here on 2026-12-14 with the same
code. Voc_FT_5x scores 9.71 dB on the rebuilt musdb30, against 9.729 dB published.

**cc30 status.** ccmixter.org stopped responding on 2026-12-14, and the Wayback Machine holds few of the takes, so cc30
couldn't be rebuilt. The HTDemucs-family models have musdb30 scores only until it can be. Downloads fall back to the
Wayback copy when there is one, and every take is checked against the SHA-1 in the manifest.
