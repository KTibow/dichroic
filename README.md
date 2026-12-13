# Dichroic

Vocal separators built from UVR-MDX-NET Voc_FT. Every one is cleaner than HTDemucs, and every one is faster: the
quickest, Voc_FT_5x, runs five times as fast and still beats it on quality.

![Every Dichroic model is faster and cleaner than HTDemucs](results/frontier.png)

Each point is one model. Voc_FT_litert is Voc_FT itself; the others trade a little quality for speed, and all of them
land above and to the right of HTDemucs. Speed is measured in a browser on a laptop with integrated graphics, where
HTDemucs runs at 4× realtime and Voc_FT_5x at 20×.

They're small enough to run there, about 650 MB for the fast ones against HTDemucs's 1.6 GB, and they also run in
PyTorch, ONNX Runtime or LiteRT, on a phone or a server GPU. On a Tesla T4 with `torch.compile`, where HTDemucs gains the
most, Voc_FT_5x is still 2.4× faster; see [`results/t4.md`](results/t4.md).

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

![How each Dichroic model was carved out of Voc_FT](results/anatomy.png)

Voc_FT is a U-Net. It reads a song as a spectrogram, a picture of the sound with time running across and pitch running
up, and passes it down through six levels, each seeing the picture at half the detail of the one above, then back up to
draw the vocals at full detail. Each level is a stack of small filters (its channels) that slide over the picture, plus
a TDF block that looks across every frequency at once, where a filter only sees a small patch. Each level down has a
quarter as much picture to look at, so the top two levels do about three quarters of the work. That's where cuts pay off.

Each Dichroic model makes some of three cuts:

- **A lower ceiling.** Voc_FT listens up to 17.6 kHz. Cutting that to 11.8 kHz leaves every level a third less
  spectrogram to work through, and 8.8 kHz halves it. Everything above the ceiling goes to the instrumental, so the
  vocals lose the airiest part of breaths and S sounds. Voc_FT_2x makes only this cut.
- **Fewer channels.** The four deepest levels go from 144–288 channels to 96–144, and the top level drops from 48
  channels to 32, or 16 in Voc_FT_5x, for some of its filters. The second level keeps all 96.
- **Smaller or missing TDFs at the top.** The top level's two TDF blocks are the most expensive ones, because they work
  on the full-detail picture. Voc_FT_3x and Voc_FT_4x_8k shrink them to 1/8 and 1/4 the size; Voc_FT_4x and Voc_FT_5x
  drop them.

Altogether, Voc_FT_5x does 26% of Voc_FT's arithmetic. Freshly cut, a model is 2 to 6 dB worse than Voc_FT, so it
then trains to imitate the full Voc_FT, run on the same clips alongside it, on 16,000 song excerpts. All five trained at
once, one per GPU on a single 8× AMD MI355X node next to three variants we didn't keep, for about three hours and $77
in all.

![Distillation wins back most of what pruning costs](results/training.png)

A few things we learned on the way:

- **Dropping blocks beats cutting band.** Voc_FT_4x keeps the 11.8 kHz band and drops the top TDFs instead. It's
  0.4 dB cleaner than the nearly-as-fast model that cuts to 8.8 kHz, which we kept as Voc_FT_4x_8k because speech
  recognizers throw away everything above 8 kHz anyway.
- **The second level's TDFs aren't optional.** A 5× model that dropped those too fell below HTDemucs.
- **No layer is 40 channels wide.** On the Adreno GPU in Snapdragon X1 Elite laptops, 40-wide layers broke WebGPU, so
  the slimming steps around that number.

## Repository

- `src/`: training (`distill.py`), evaluation, ONNX and LiteRT export, charts
- `scripts/`: launching on the MI355X node, exporting, benchmarking on WebGPU, publishing to Hugging Face
- `configs/`: the training lineup
- `results/`: model metrics (`models.json`), WebGPU and [Tesla T4](results/t4.md) benchmarks, full training logs
