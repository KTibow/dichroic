# How we measured

**The machine** is a mini PC: Ryzen 5 3501U, Radeon Vega 8 integrated GPU, 8 GB of RAM, Chromium 153, LiteRT.js 2.6.0 in
fp16. Other things run on it, so each number is the median of three passes in shuffled order.

**Speed vs HTDemucs** times one chunk going through the model, with both sides in LiteRT.js on WebGPU. Two things to know:

- HTDemucs was timed on 2026-12-12 (4.04× realtime) and the rest on 2026-12-14. The file we timed is gone, so we couldn't
  rerun it. The Voc_FT models ran on both days and were 7% faster the second time, so we credit HTDemucs with the same
  7%: 4.34×.
- The Voc_FT names are rounded, sometimes generously: Voc_FT_4x is really 3.4×. Trust the table.

**Better Lyrics Composer** on the charts is the HTDemucs people actually get in that app: ONNX Runtime Web, a whole song,
chunks overlapping by 25%. The overlap alone makes it do a third more work. Through the same app's pipeline, without
overlap, Dichroic does whole songs at 4.9× (Voc_FT_litert) to 41× (HTD_8k_d1) realtime.

**CPU** is whole songs on one thread, the way Composer does it.

**T4** is PyTorch on Colab, one chunk at a time, STFT included. "Compiled" means `torch.compile` with fp16, and all the
Dichroic points on that chart use it. The HTD models were timed with random weights, which doesn't change GPU speed.
[All the T4 numbers](../results/t4.md).

**Vocal SDR** is the average over a 30-second clip from each of the 50 MUSDB18-HQ test songs, with no overlap.
[Rebuild the clips and check](../eval).

Not measured: the HTD models on an NPU. Voc_FT runs at 34× realtime on a Snapdragon X Elite's, but an older cut-down
HTDemucs gave wrong answers there in fp16, so don't assume.

## Rerun it

`make_jobs.py` writes the job files, then `run_browser.sh` runs everything into `results/browser/`. The Composer parts
need a Composer checkout and a build of its benchmark page; the script's header says which. Then `src/collect_results.py`,
`src/update_models.py` and `src/plot_devices.py` turn the raw numbers into the tables and charts.
