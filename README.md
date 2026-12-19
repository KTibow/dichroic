# Dichroic

Dichroic pulls the vocals out of songs, fast. Six of its models beat HTDemucs on speed and quality at the same time. The
other five give up a little quality to go absurdly fast: up to 1,200× realtime on a T4, or an hour of music in about
three seconds.

![Speed against quality: HTDemucs sits far inside the Dichroic frontier](results/frontier.png)

They're built for WebGPU, so you don't need a T4. That chart is from a mini PC with a weak integrated GPU, and the
fastest model there still gets through a 3.5-minute song in 5 seconds. Here are the same charts for a
[T4](results/frontier_t4.png) and a [CPU](results/frontier_cpu.png).

## Pick a model

Start with Voc_FT_3x. Go up the table for cleaner vocals, down for speed.

| Model | Speed vs HTDemucs* | Vocal SDR | Download | Good for |
|---|---:|---:|---:|---|
| [Voc_FT_litert](https://huggingface.co/KTibow/Voc_FT_litert) | 1.2× | 11.22 dB | 34 MB | the cleanest vocals |
| [Voc_FT_2x](https://huggingface.co/KTibow/Voc_FT_2x) | 1.9× | 11.08 dB | 30 MB | nearly as clean, much faster |
| [Voc_FT_3x](https://huggingface.co/KTibow/Voc_FT_3x) | 2.9× | 10.56 dB | 10 MB | most things |
| [Voc_FT_4x](https://huggingface.co/KTibow/Voc_FT_4x) | 3.4× | 10.22 dB | 9 MB | karaoke |
| [Voc_FT_4x_8k](https://huggingface.co/KTibow/Voc_FT_4x_8k) | 3.7× | 10.05 dB | 10 MB | transcribing lyrics |
| [Voc_FT_5x](https://huggingface.co/KTibow/Voc_FT_5x) | 4.9× | 9.73 dB | 9 MB | the fastest that still beats HTDemucs on quality |
| *HTDemucs* | *1×* | *9.22 dB* | | |
| [HTD_16k](https://huggingface.co/KTibow/HTD_16k) | 6.5× | 9.00 dB | 26 MB | close to HTDemucs quality, much faster |
| [HTD_11k](https://huggingface.co/KTibow/HTD_11k) | 8.3× | 8.89 dB | 33 MB | barely worse, another 1.3× faster |
| [HTD_11k_Fast](https://huggingface.co/KTibow/HTD_11k_Fast) | 9.6× | 8.74 dB | 26 MB | a bit faster still |
| [HTD_8k](https://huggingface.co/KTibow/HTD_8k) | 12× | 8.43 dB | 26 MB | transcribing huge libraries |
| [HTD_8k_d1](https://huggingface.co/KTibow/HTD_8k_d1) | 15× | 7.96 dB | 25 MB | as fast as it gets |

\* On a Vega 8 iGPU with WebGPU. [How we measured](bench/README.md).

The 8k models ignore everything above about 8 kHz. Speech recognizers do too, but you'd miss it in music. The HTD models
are a second try; the [first series](#the-first-htd-series) was slower for its quality, and only HTD_8k_d1 made the cut.

## Run one

Every model does the same job: spectrogram of the mix in, spectrogram of the vocals out. You handle the audio on either
side. Each download page has the steps, a `.tflite` for browsers and an `.onnx` for everything else, or you can start
from the PyTorch code:

| | STFT size | Chunk | Multiply output by | PyTorch |
|---|---:|---:|---:|---|
| Voc_FT models | 7680 | 523,264 samples | 1.021 | [`vocft_core.py`](src/vocft_core.py) |
| HTD models | 4096 | 343,040 samples | 1 | [`htd_student.py`](src/htd_student.py) |

Both use 44.1 kHz stereo and a hop of 1024. Want the instrumental? Subtract the vocals from the mix.

## How we made them

We took two good, slow models, cut out the expensive parts, and trained what was left to copy
UVR-MDX-NET Voc_FT, the cleaner of the two.

### Cutting down Voc_FT

![What each Voc_FT model cut](results/anatomy.png)

Voc_FT looks at a song's spectrogram at six zoom levels, from full detail down to a blurry thumbnail and back up. The two
most detailed levels do about three quarters of the work, so that's where we cut:

- **Less treble.** Voc_FT listens up to 17.6 kHz. Stopping at 11.8 or 8.8 kHz leaves a third to a half less to process.
  You lose some air in breaths and S sounds.
- **Fewer channels.** Every level but the second gets slimmer, the deepest ones by half.
- **Smaller TDFs.** These blocks compare every frequency with every other, which is very slow at full detail. We shrank
  the top ones or removed them.

Voc_FT_5x does a quarter of the math that Voc_FT does. Right after cutting, the models were 2 to 6 dB worse. Training
them on 16,000 song excerpts won most of that back, and took three hours and $77 on eight MI355Xs.

![Training wins back most of what cutting costs](results/training.png)

### Cutting down HTDemucs

![What each HTD model cut](results/anatomy_htd.png)

HTDemucs is really two networks. One looks at the spectrogram, the other listens to the raw waveform, and a transformer
compares notes between them. We cut the waveform half completely. That left two of the transformer's five layers with
nothing to compare, so they went too.

Then we cut the treble and gave the transformer coarser time steps. In the two most detailed levels, the DConvs (small
filters that run along time) normalize with fixed statistics instead of measuring each song, so that step folds into
the convolution before it. What's left does 11 to 23% of HTDemucs's math. The second series took about eight hours and $10
of rented RTX 3090s, experiments included. [More on that here](htd).

#### The first HTD series

The first series (HTD_16k_HQ, HTD_11k_HQ, an older HTD_11k_Fast and HTD_8k_Fast) cut the decoder's DConvs instead and
kept the normalization as it was. Each model in the second series is 0.2 to 0.3 dB cleaner than the one it replaced, and
at least as fast in LiteRT.js on WebGPU, so we didn't release the first. On a T4 under PyTorch it's the other way round:
the second series is 8 to 18% slower ([T4 numbers](results/t4.md)). HTD_8k_d1, the fastest, is from it: we tried a
second-series version, which tied it on quality.

### What we learned

- **Removing a whole block can beat shrinking everything.** Voc_FT_4x lost its top TDFs but kept more treble, and it's
  cleaner than Voc_FT_4x_8k at nearly the same speed.
- **Some blocks you can't touch.** Removing the second level's TDFs as well cost another 0.4 dB.
- **Check what a pilot run calls free.** One said the decoder's DConvs were, so the first HTD series cut them. They
  were worth 0.4 dB. The second series keeps them and gets its speed back by folding the normalization, which costs LiteRT.js on
  WebGPU far more time than its arithmetic suggests.
- **Avoid layers 40 channels wide.** They break WebGPU on Snapdragon X1 Elite laptops.

## Going even faster

LiteRT.js is the easy way to run these in a browser. The fastest is [our own WebGPU engine](htd/engine), which runs the
HTD models up to twice as fast again: 98× realtime for HTD_8k_d1 on that same mini PC. It's rough, and for now it only
loads our raw training exports, not the files on Hugging Face.

There are more numbers for [T4s](results/t4.md), and [`eval/`](eval) has everything you need to check our quality scores
or test your own model.
