#!/usr/bin/env python3
"""Write each channel of a recording as its own mono 16-bit WAV, aligned with the mixed WAV.

Both channels are resampled to --sample-rate and trimmed to the shorter one, then multiplied by the scale that
make_mixed_audio.py applied to the mix (from its manifest), so inLine + outLine equals the mixed WAV
(to within rounding). The sum is checked against the existing mixed WAV when it is available.
"""

import argparse
import csv
import wave
from pathlib import Path

import numpy as np

from make_mixed_audio import write_wav
from plot_babel_fbank_tsne import load_channel
from visualize_babel_diarization import find_audio_pair


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as handle:
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--records", nargs="+", required=True, help="corpus/audio_record_id")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--mixed-dir", type=Path, required=True, help="folder with the mixed WAVs and manifest.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.mixed_dir / "manifest.csv") as handle:
        scales = {row["record"]: float(row["scale_applied"]) for row in csv.DictReader(handle)}

    for entry in args.records:
        corpus, record_id = entry.split("/")
        _, inline_path, outline_path = find_audio_pair(args.babel_root, corpus, args.split, record_id)
        wave_in, _ = load_channel(inline_path, args.sample_rate)
        wave_out, _ = load_channel(outline_path, args.sample_rate)
        length = min(wave_in.shape[1], wave_out.shape[1])
        scale = scales.get(record_id, 1.0)
        channels = {"inLine": wave_in[0, :length].numpy() * scale, "outLine": wave_out[0, :length].numpy() * scale}
        quantised = {}
        for name, samples in channels.items():
            write_wav(args.out_dir / f"{record_id}_{name}.wav", samples, args.sample_rate)
            quantised[name] = np.clip(np.round(samples * 32767.0), -32768, 32767).astype(np.int64)
        message = (f"[done] {entry}: {length / args.sample_rate:.1f} s, scale {scale:.4f}, "
                   f"peak inLine {np.abs(channels['inLine']).max():.3f}, outLine {np.abs(channels['outLine']).max():.3f}")
        mixed_path = args.mixed_dir / f"{record_id}.wav"
        if mixed_path.is_file():
            mixed = read_wav(mixed_path).astype(np.int64)
            n = min(len(mixed), length)
            diff = np.abs(quantised["inLine"][:n] + quantised["outLine"][:n] - mixed[:n]).max()
            message += f"; max |inLine + outLine - mixed WAV| = {diff} LSB (lengths {length} vs {len(mixed)} samples)"
        print(message, flush=True)


if __name__ == "__main__":
    main()
