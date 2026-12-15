// Builds Better Lyrics Composer's Dichroic host code (its STFT, iSTFT and the chunk loop that overlaps them with the
// model) into one browser module, from a Composer checkout, so bench/litert_bench.mjs can time any Dichroic model on a
// whole song exactly the way Composer runs one. Composer is AGPL-3.0, so its code isn't copied into this repo; it's
// read from the checkout at run time.
//
// Composer's spectral.ts hardcodes the Voc_FT family's transform (n_fft 7680, 512 frames, gain 1.021). For the
// HTDemucs family those three constants are swapped (4096, 336, 1.0); nothing else changes.
import fs from "node:fs";
import path from "node:path";

const FAMILY = {
  512: { nFft: 7680, frames: 512, gain: 1.021 },
  336: { nFft: 4096, frames: 336, gain: 1.0 },
};

export async function buildHost(composerRoot, frames) {
  const f = FAMILY[frames];
  const dir = path.join(composerRoot, "src/audio/separation/dichroic");
  const pnpm = path.join(composerRoot, "node_modules/.pnpm");
  const esb = fs.readdirSync(pnpm).find((d) => /^esbuild@/.test(d));
  const { transform } = await import(path.join(pnpm, esb, "node_modules/esbuild/lib/main.js"));
  const strip = async (file, edit = (s) => s) => {
    let src = fs.readFileSync(path.join(dir, file), "utf8");
    src = edit(src).replace(/^import .*$/gm, "").replace(/^export \{[^}]*\};?$/gm, "");
    return (await transform(src, { loader: "ts" })).code;
  };
  const swap = (s, re, v) => {
    if (!re.test(s)) throw new Error(`Composer's spectral.ts changed: ${re} not found`);
    return s.replace(re, v);
  };
  const fft = await strip("fft.ts");
  const spectral = await strip("spectral.ts", (s) => {
    s = swap(s, /const N_FFT = \d+;/, `const N_FFT = ${f.nFft};`);
    s = swap(s, /const FRAMES = \d+;/, `const FRAMES = ${f.frames};`);
    return swap(s, /const COMPENSATE = [\d.]+;/, `const COMPENSATE = ${f.gain};`);
  });
  const demix = await strip("demix.ts");
  return `${fft}\n${spectral}\nconst log = () => {};\n${demix}\nexport { demixVocals, CHUNK_SAMPLES };\n`;
}
