# Dichroic

Vocal separators built from UVR-MDX-NET Voc_FT. In the browser they run at 1.3× to 5× the speed of HTDemucs, and every one
of them pulls out cleaner vocals.

![Every Dichroic model is faster and cleaner than HTDemucs](results/frontier.png)

The fastest, Voc_FT_5x, separates at 20× realtime on a mini PC's integrated GPU and still beats HTDemucs. The cleanest is
Voc_FT itself, which turns out to be faster than HTDemucs once it's on LiteRT. All of them need less memory too: about
650 MB for the fast ones against HTDemucs's 1.6 GB. As far as we know, nothing else at these speeds separates vocals as cleanly.

## Models

| Model | Speed | Vocal SDR | Download | Use it for |
|---|---:|---:|---:|---|
| HTDemucs | 1× | 11.41 dB | | the reference |
| [Voc_FT_litert](https://huggingface.co/KTibow/Voc_FT_litert) | 1.32× | **13.54 dB** | 34 MB | the cleanest vocals; Voc_FT itself |
| [Voc_FT_2x](https://huggingface.co/KTibow/Voc_FT_2x) | 1.92× | **13.22 dB** | 30 MB | near-Voc_FT quality at twice the speed |
| [Voc_FT_3x](https://huggingface.co/KTibow/Voc_FT_3x) | 2.81× | **12.70 dB** | 10 MB | the balanced pick |
| [Voc_FT_4x](https://huggingface.co/KTibow/Voc_FT_4x) | 3.44× | **12.35 dB** | 9 MB | fast music and karaoke |
| [Voc_FT_4x_8k](https://huggingface.co/KTibow/Voc_FT_4x_8k) | 3.63× | **11.96 dB** | 10 MB | speech recognition and lyric alignment (8.8 kHz band) |
| [Voc_FT_5x](https://huggingface.co/KTibow/Voc_FT_5x) | 4.99× | **11.61 dB** | 9 MB | the fastest: 20× realtime |

Speed is LiteRT.js on WebGPU in fp16, on the Radeon Vega 8 iGPU of a Ryzen 5 3501U, with no overlap, as a multiple of
HTDemucs on the same setup (4.0× realtime). Vocal SDR is averaged over 50 MUSDB18-HQ excerpts and 50 ccMixter a cappellas
mixed over MUSDB18-HQ accompaniments. Download is the fp16 ONNX; each repo also has a LiteRT `.tflite` for WebGPU and NPUs.

## Running them

Each model maps a mixture's spectrogram to the vocals' spectrogram, one 11.9 s chunk at a time: STFT 44.1 kHz stereo
with `n_fft = 7680` and `hop = 1024`, keep the lowest `dim_f` bins, run, then inverse STFT and scale by 1.021. The model
cards spell out the steps and tensor shapes, and [`src/vocft_core.py`](src/vocft_core.py) does it all in PyTorch.

## How they were made

Each model starts as Voc_FT with its band cut and its layers narrowed, initialized from Voc_FT's own weights. That costs
2 to 6 dB. Then it trains to match the full Voc_FT, computed on the fly, on 16,000 song excerpts. They trained side
by side, one per GPU on a single 8× AMD MI355X node, for about three hours and $77 in all.

![Distillation wins back most of what pruning costs](results/training.png)

A few things we learned on the way:

- **Dropping a block beats cutting band.** Voc_FT_4x keeps the 11.8 kHz band and drops the top-level TDF block instead. It's
  0.4 dB cleaner than the nearly-as-fast model that cuts to 8.8 kHz, which we kept as Voc_FT_4x_8k because speech recognizers
  throw away everything above 8 kHz anyway.
- **The second TDF block isn't optional.** A 5× model without it fell below HTDemucs.
- **Avoid 40-wide layers.** They broke WebGPU on Adreno GPUs, like the one in Snapdragon X1 Elite laptops, so none of these models has one.

## Repository

- `src/`: training (`distill.py`), evaluation, ONNX and LiteRT export, charts
- `scripts/`: launching on the MI355X node, exporting, benchmarking on WebGPU, publishing to Hugging Face
- `configs/`: the training lineup
- `results/`: model metrics (`models.json`), WebGPU benchmarks, full training logs
