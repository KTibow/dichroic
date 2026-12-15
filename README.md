# Dichroic

Vocal separators for the browser, in two families, both trained to imitate UVR-MDX-NET Voc_FT. On WebGPU, every one is
faster than HTDemucs:

- **The Voc_FT family** is Voc_FT and cut-down copies of it. Each is also cleaner than HTDemucs: the fastest,
  Voc_FT_5x, runs 4.9× as fast and still scores 0.5 dB higher.
- **The HTDemucs family** is HTDemucs cut down to its frequency branch and retrained. It gives up 0.4 to 1.3 dB for
  5.6× to 14× HTDemucs's speed.

![Every Dichroic model is faster than HTDemucs on WebGPU](results/frontier.png)

Each point is one model, timed in LiteRT.js on the integrated GPU of a Ryzen 5 3501U laptop. HTDemucs runs at 4.3×
realtime there in LiteRT.js, and that's what the model names count from. Better Lyrics Composer runs it through ONNX
Runtime Web with 25% overlap, which comes to 1.9× realtime for a whole song; the same song through Composer's pipeline takes
the Dichroic models 4.9× to 41× realtime. There are charts for a [laptop CPU](results/frontier_cpu.png) and a
[server GPU](results/frontier_t4.png) too: on both, the HTDemucs family and Voc_FT_3x on up are faster than HTDemucs.

## Models

| Model | Speed | Vocal SDR | Download | Use it for |
|---|---:|---:|---:|---|
| HTDemucs | 1× | 9.22 dB | | the reference |
| [Voc_FT_litert](https://huggingface.co/KTibow/Voc_FT_litert) | 1.2× | **11.22 dB** | 34 MB | the cleanest vocals; Voc_FT itself |
| [Voc_FT_2x](https://huggingface.co/KTibow/Voc_FT_2x) | 1.9× | **11.08 dB** | 30 MB | near-Voc_FT quality at twice the speed |
| [Voc_FT_3x](https://huggingface.co/KTibow/Voc_FT_3x) | 2.8× | **10.56 dB** | 10 MB | the balanced pick |
| [Voc_FT_4x](https://huggingface.co/KTibow/Voc_FT_4x) | 3.4× | **10.22 dB** | 9 MB | fast music and karaoke |
| [Voc_FT_4x_8k](https://huggingface.co/KTibow/Voc_FT_4x_8k) | 3.7× | **10.05 dB** | 10 MB | speech recognition and lyric alignment (8.8 kHz band) |
| [Voc_FT_5x](https://huggingface.co/KTibow/Voc_FT_5x) | 4.9× | **9.73 dB** | 9 MB | the fastest that's still cleaner than HTDemucs |
| [HTD_16k_HQ](https://huggingface.co/KTibow/HTD_16k_HQ) | 5.6× | 8.81 dB | 32 MB | the cleanest of the HTDemucs family (16.5 kHz band) |
| [HTD_11k_HQ](https://huggingface.co/KTibow/HTD_11k_HQ) | 8.4× | 8.66 dB | 32 MB | 0.15 dB under HTD_16k_HQ at 1.5× its speed (11.0 kHz band) |
| [HTD_11k_Fast](https://huggingface.co/KTibow/HTD_11k_Fast) | 9.2× | 8.48 dB | 25 MB | a lighter transformer than HTD_11k_HQ |
| [HTD_8k_Fast](https://huggingface.co/KTibow/HTD_8k_Fast) | 12× | 8.21 dB | 25 MB | lyric alignment and speech recognition, fast (8.3 kHz band) |
| [HTD_8k_d1](https://huggingface.co/KTibow/HTD_8k_d1) | 14× | 7.96 dB | 25 MB | the fastest: 62× realtime |

Speed is one chunk through the model in LiteRT.js on WebGPU in fp16, on the Radeon Vega 8 iGPU of a Ryzen 5 3501U,
as a multiple of HTDemucs in the same runtime. The Voc_FT names come from the first round of that benchmark; Voc_FT
itself has measured 1.2× to 1.3×. Vocal SDR is the mean over 50 thirty-second excerpts of the MUSDB18-HQ test set
([`eval/`](eval)). Download is the fp16 ONNX; each repo also has a LiteRT `.tflite` for WebGPU and NPUs. The model
pages have per-model numbers, and [`results/models.json`](results/models.json) has all of them.

## Running them

Each model maps a mixture's spectrogram to the vocals' spectrogram, one chunk at a time, with no overlap: STFT 44.1 kHz
stereo with `hop = 1024`, keep the lowest `dim_f` bins, run, then inverse STFT.

| Family | `n_fft` | Chunk | Output gain | Reference code |
|---|---:|---:|---:|---|
| Voc_FT | 7680 | 523,264 samples (11.9 s) | × 1.021 | [`src/vocft_core.py`](src/vocft_core.py) |
| HTDemucs | 4096 | 343,040 samples (7.8 s) | none | [`src/htd_student.py`](src/htd_student.py) |

The model cards spell out the tensor shapes. Both families run in PyTorch, ONNX Runtime and LiteRT. The HTDemucs
family's fp16 files keep their normalization statistics in fp32, so loud songs don't overflow.

## How they were made

![How each Voc_FT-family model was carved out of Voc_FT](results/anatomy.png)

Voc_FT is a U-Net. It reads a song as a spectrogram, a picture of the sound with time running across and pitch running
up, and passes it down through six levels, each seeing the picture at half the detail of the one above, then back up to
draw the vocals at full detail. Each level is a stack of small filters (its channels) that slide over the picture, plus
a TDF block that looks across every frequency at once, where a filter only sees a small patch. Each level down has a
quarter as much picture to look at, so the top two levels do about three quarters of the work. That's where cuts pay off.

Each Voc_FT-family model makes some of three cuts:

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

The HTDemucs family starts from HTDemucs instead. It keeps the frequency branch (the half that reads a spectrogram,
like Voc_FT) and drops the time branch, keeps three of the five transformer layers, and cuts the band to 16.5, 11.0 or
8.3 kHz. The bottleneck can pool time before the transformer, and every model drops the decoder's DConv blocks.
Then it trains to imitate Voc_FT the same way, eight models at once on an 8× RTX 3090 node for two hours, about $3.
[`htd/`](htd) has the details.

A few things we learned on the way:

- **Dropping blocks beats cutting band.** Voc_FT_4x keeps the 11.8 kHz band and drops the top TDFs instead. It's
  0.2 dB cleaner than the nearly-as-fast model that cuts to 8.8 kHz (0.6 dB on ccMixter a cappellas), which we kept
  as Voc_FT_4x_8k because speech recognizers throw away everything above 8 kHz anyway.
- **The second level's TDFs aren't optional.** A 5× model that dropped those too lost another 0.4 dB.
- **No layer is 40 channels wide.** On the Adreno GPU in Snapdragon X1 Elite laptops, 40-wide layers broke WebGPU, so
  the slimming steps around that number.
- **Predicted quality isn't measured quality.** The HTDemucs family's shapes were picked with a model that predicted
  scores from training-free fits. It expected HTD_16k_HQ to match HTDemucs; trained, it scores 0.4 dB below.

## Other hardware, and the fastest engines

On a [Tesla T4](results/t4.md), compiled PyTorch runs the HTDemucs family 4× to 8× as fast as compiled HTDemucs, and the
Voc_FT family from 0.5× to 2×. On a laptop CPU in the browser (one thread, as Composer runs it), HTDemucs manages 0.34×
realtime, Voc_FT_5x 0.81× and HTD_8k_d1 4.8×. On the Snapdragon X Elite's NPU, Voc_FT itself ran at 34× realtime in
earlier tests, while an older cut-down HTDemucs gave wrong output in fp16; the HTDemucs family hasn't been tried there
([notes](https://github.com/KTibow/music-research-archive)).

LiteRT.js isn't the fastest way to run these models. Here are the fastest engines we know of on the same Vega 8,
one chunk through the model:

| Models | Engine | Speed | vs LiteRT.js |
|---|---|---:|---:|
| HTDemucs family | vocal-frontier's WebGPU engine ([`htd/engine`](htd/engine)) | 41× (HTD_16k_HQ) to 97× (HTD_8k_d1) realtime | 1.6–2.0× |
| Voc_FT family | vocal-frontier's WebGPU engine | | 1.1–1.2× (on pruned Voc_FT, 2026-12-08) |
| HTDemucs | LiteRT.js | 4.3× realtime | 1× |
| HTDemucs | ONNX Runtime Web, as Composer runs it | 1.9× realtime, whole song with 25% overlap | |

## Evaluation

[`eval/`](eval) rebuilds the test sets and scores any model. Vocal SDR here is on MUSDB18-HQ alone. Earlier versions of
this README averaged it with a second set, ccMixter a cappellas laid over MUSDB18-HQ accompaniments; ccmixter.org is
down, so that set can't be rebuilt for the new models yet. The Voc_FT family's scores on both are in `models.json`.

## Repository

- `src/`: training (`distill.py`), the HTDemucs-family model (`htd_student.py`), ONNX and LiteRT export, charts
- `eval/`: test sets and scoring
- `bench/`: browser benchmarks (LiteRT.js, and Composer's own separation), `run_browser.sh` to rerun them all
- `htd/`: how the HTDemucs family was made, and vocal-frontier's WebGPU engine for it
- `scripts/`: launching training, exporting, publishing to Hugging Face
- `results/`: model metrics (`models.json`, `frontier.json`), the [Tesla T4](results/t4.md) and browser benchmarks,
  training logs
