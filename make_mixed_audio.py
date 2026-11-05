#!/usr/bin/env python3
"""Mix inLine + outLine into one mono 16-bit WAV per recording (the same sum the diarization runs use).

Both channels are resampled to --sample-rate and trimmed to the shorter one before summing. If the sum would clip,
the whole file is scaled down by one factor (logged in the manifest) so relative levels are preserved.
"""

import argparse
import csv
import wave
from pathlib import Path

import numpy as np

from plot_babel_fbank_tsne import load_channel
from visualize_babel_diarization import find_audio_pair


def write_wav(path: Path, samples: np.ndarray, sample_rate: int):
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--records", nargs="+", required=True, help="corpus/audio_record_id")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for entry in args.records:
        corpus, record_id = entry.split("/")
        _, inline_path, outline_path = find_audio_pair(args.babel_root, corpus, args.split, record_id)
        wave_in, _ = load_channel(inline_path, args.sample_rate)
        wave_out, _ = load_channel(outline_path, args.sample_rate)
        length = min(wave_in.shape[1], wave_out.shape[1])
        mixed = (wave_in[0, :length] + wave_out[0, :length]).numpy()
        peak = float(np.abs(mixed).max())
        scale = 0.99 / peak if peak > 0.99 else 1.0
        write_wav(args.out_dir / f"{record_id}.wav", mixed * scale, args.sample_rate)
        manifest.append([corpus, record_id, f"{record_id}.wav", f"{length / args.sample_rate:.1f}", f"{peak:.3f}", f"{scale:.4f}"])
        print(f"[done] {entry}: {length / args.sample_rate:.1f} s, peak {peak:.3f}, scale {scale:.4f}", flush=True)

    with open(args.out_dir / "manifest.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["corpus", "record", "file", "duration_s", "mixed_peak_before_scaling", "scale_applied"])
        writer.writerows(manifest)


if __name__ == "__main__":
    main()
