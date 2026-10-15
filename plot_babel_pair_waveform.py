#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torchaudio
import torch


def load_channel(path: Path, target_rate: int) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != target_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_rate)
    return waveform[0]


def main():
    parser = argparse.ArgumentParser(description="Overlay paired Babel inLine/outLine waveforms.")
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--corpus", default="IARPA_BABEL_BP_101")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--record-id", default="BABEL_BP_101_10470_20111118_172644")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    audio_dir = args.babel_root / args.corpus / "conversational" / args.split / "audio"
    paths = {}
    for channel in ("inLine", "outLine"):
        candidates = [p for p in audio_dir.glob(f"{args.record_id}_{channel}.*")
                      if p.suffix.lower() in {".sph", ".wav"}]
        if not candidates:
            raise FileNotFoundError(f"Missing {channel} audio under {audio_dir}")
        paths[channel] = candidates[0]

    signals = {channel: load_channel(path, args.sample_rate) for channel, path in paths.items()}
    common_length = min(signal.numel() for signal in signals.values())
    first = max(0, round(args.start * args.sample_rate))
    last = min(common_length, first + round(args.duration * args.sample_rate))
    if last <= first:
        raise ValueError("Requested excerpt is outside the recording.")

    times = np.arange(first, last) / args.sample_rate
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    ax.plot(times, signals["inLine"][first:last].numpy(),
            color="#2878b5", linewidth=0.55, label="inLine (Speaker A)")
    ax.plot(times, signals["outLine"][first:last].numpy(),
            color="#e87524", linewidth=0.55, alpha=0.8, label="outLine (Speaker B)")
    ax.set_title(f"{args.record_id}: channel waveforms")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"Saved: {args.output}")
    print(f"Plotted {last - first} samples at {args.sample_rate} Hz, {times[0]:.2f}-{times[-1]:.2f} s")


if __name__ == "__main__":
    main()
