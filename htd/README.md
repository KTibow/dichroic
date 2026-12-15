# How the HTDemucs family was made

![What each HTD model cut from HTDemucs](../results/anatomy_htd.png)

Each `HTD_*` model is HTDemucs's frequency branch alone, vocals only, cut down and then trained to imitate Voc_FT.
The reference definition for using them is [`src/htd_student.py`](../src/htd_student.py); this folder holds the code
that made them.

1. **Start from HTDemucs.** The weights come from `htdemucs_ft`'s vocals model (Meta, MIT, checkpoint
   `04573f0d`). The time branch is dropped. The frequency branch keeps its four encoder and decoder levels and three
   of the five transformer layers (0, 2 and 4), and is cut further per model: the frequency band (768, 1024 or 1536
   of 2049 bins, so 8.3, 11.0 or 16.5 kHz), time pooling before the transformer (2× or 4×), the transformer's
   feed-forward width, the deepest level's width, and the decoder's DConv blocks (removed in every model).
   `arch.py` is the configurable model; `prep_s2.py` slices the HTDemucs weights into each shape and refits the cut
   layers by least squares (`quality_oracle.py`).
2. **Distill toward Voc_FT.** `distill_htd.py` runs Voc_FT on every training crop as the teacher and trains on
   waveform L1 plus multi-resolution STFT magnitude loss, with an EMA of the weights. All eight models trained at
   once, one per GPU, on a rented 8× RTX 3090 node for 2 hours (about 14,000 steps each, about $3 in all):
   `scripts/launch_htd_8gpu.sh` with `configs/lineup_htd_s2.json`. Logs: `results/logs/HTD_*`.

The shapes were picked by Gemini (Antigravity), using a speed model (`speed_oracle.py`) and a quality model that
predicted scores from training-free fits. The quality model was too optimistic for the larger models: it predicted
HTD_16k_HQ would match HTDemucs, and it measures 0.4 dB below HTDemucs on musdb30.

Every model also dropped the decoder's DConv blocks, and that probably wasn't free. The call came from two
stage 1 pairs whose final scores landed within 0.01 dB. One was a weak, heavily slimmed model. In the other, at 16.5 kHz,
the model without them (in the top two decoder levels) had trailed by 0.58 and 0.53 dB at the two earlier checks. At 11 kHz, the stage 1 model that kept them scored 11.80 dB
against Voc_FT after 4,400 steps; HTD_11k_HQ, without them, reached 11.04 after 14,000. An earlier 11 kHz model that kept
them scores 9.11 dB on musdb30 to HTD_11k_HQ's 8.66, but it also trained longer, on different data. Best guess: 0.3 to
0.5 dB lost, for 6 to 9% more speed on a Vega 8.

The scripts are kept as they were run; their paths are the build machine's.

## The fastest engine for them

`engine/` is a WebGPU engine just for these models: hand-written WGSL kernels, fp16 storage with every statistic in fp32.
It started in vocal-frontier, and Gemini made it another 17% faster here (171 to 142 ms on an uncut-width 11 kHz model).
It runs the published models 1.6–2.0× faster than LiteRT.js on the same GPU.
`bench/bench_gpu.mjs` times it in headless Chromium:

    node htd/bench/bench_gpu.mjs jobs.json   # [{"url": "/results/s2_runs/runs/HTD_11k_Fast/core.onnx", ...}]

It reads the ONNX files the training run exported (`torch.onnx.export` of `arch.py`), not the deployment exports in
`dist/`.
