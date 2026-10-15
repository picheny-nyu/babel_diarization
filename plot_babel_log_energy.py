#!/usr/bin/env python3
"""Plot channel-wise short-time log-energy histograms for a Babel corpus split."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

TORCHAUDIO = None


def get_torchaudio():
    global TORCHAUDIO
    if TORCHAUDIO is None:
        import torchaudio
        TORCHAUDIO = torchaudio
    return TORCHAUDIO


def configure_audio_backend():
    torchaudio = get_torchaudio()
    set_backend = getattr(torchaudio, "set_audio_backend", None)
    if callable(set_backend):
        try:
            set_backend("sox_io")
        except Exception:
            pass


def find_channel_pairs(corpus_dir: Path, split: str):
    """Find inLine/outLine audio pairs in conversational and scripted branches."""
    pairs = []
    suffix_pattern = re.compile(r"^(?P<record>.+)_(?P<channel>inline|outline)$", re.IGNORECASE)

    for branch in ("conversational", "scripted"):
        audio_dir = corpus_dir / branch / split / "audio"
        if not audio_dir.is_dir():
            continue

        channels = {"inline": {}, "outline": {}}
        for path in sorted(audio_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".sph", ".wav"}:
                continue
            match = suffix_pattern.match(path.stem)
            if match:
                channel = match.group("channel").lower()
                channels[channel].setdefault(match.group("record"), path)

        for record_id in sorted(channels["inline"].keys() & channels["outline"].keys()):
            pairs.append((branch, record_id, channels["inline"][record_id], channels["outline"][record_id]))

    return pairs


def load_channel_energy(path: Path, target_sample_rate: int, frame_ms: float, hop_ms: float):
    torchaudio = get_torchaudio()
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)

    frame_length = round(frame_ms * target_sample_rate / 1000.0)
    hop_length = round(hop_ms * target_sample_rate / 1000.0)
    if waveform.shape[1] < frame_length:
        return torch.empty(0, dtype=torch.float32)

    window = torch.hamming_window(frame_length, periodic=False, dtype=waveform.dtype)
    frames = waveform[0].unfold(0, frame_length, hop_length)
    energy = ((frames * window) ** 2).sum(dim=-1)
    energy_db = 10.0 * torch.log10(energy.clamp_min(1e-12))
    return energy_db.cpu()


def main():
    parser = argparse.ArgumentParser(description="Plot inLine/outLine short-time log-energy histograms.")
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--corpus", default="IARPA_BABEL_BP_101")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--key", default=None, help="Optional recording ID to plot by itself.")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG for one pooled histogram.")
    parser.add_argument("--per-recording", action="store_true", help="Write one histogram PNG per recording pair.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for per-recording PNGs.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--frame-ms", type=float, default=25.0)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument("--db-min", type=float, default=-120.0)
    parser.add_argument("--db-max", type=float, default=20.0)
    args = parser.parse_args()

    if args.per_recording and args.output_dir is None:
        parser.error("--output-dir is required with --per-recording")
    if not args.per_recording and args.output is None:
        parser.error("--output is required unless --per-recording is selected")
    if args.db_min >= args.db_max:
        parser.error("--db-min must be less than --db-max")

    configure_audio_backend()
    corpus_dir = args.babel_root / args.corpus
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    pairs = find_channel_pairs(corpus_dir, args.split)
    if args.key:
        pairs = [pair for pair in pairs if pair[1] == args.key]
    if not pairs:
        raise RuntimeError(f"No inLine/outLine audio pairs found for {args.corpus}/{args.split}")

    bin_edges = np.linspace(args.db_min, args.db_max, args.bins + 1)
    pooled_energy = {"inLine": [], "outLine": []}
    per_recording = []
    skipped = []
    for index, (branch, record_id, in_path, out_path) in enumerate(pairs, 1):
        try:
            inline = load_channel_energy(in_path, args.sample_rate, args.frame_ms, args.hop_ms).numpy()
            outline = load_channel_energy(out_path, args.sample_rate, args.frame_ms, args.hop_ms).numpy()
            if not inline.size or not outline.size:
                raise RuntimeError("No energy frames in one or both channel files")

            if args.per_recording:
                inline_hist, _ = np.histogram(inline, bins=bin_edges, density=True)
                outline_hist, _ = np.histogram(outline, bins=bin_edges, density=True)
                per_recording.append((branch, record_id, inline_hist, outline_hist))
            else:
                pooled_energy["inLine"].append(inline)
                pooled_energy["outLine"].append(outline)
        except Exception as exc:
            skipped.append((record_id, str(exc)))
            print(f"[skip] {branch}/{record_id}: {exc}", flush=True)
        if index % 10 == 0 or index == len(pairs):
            print(f"Processed {index}/{len(pairs)} recording pairs", flush=True)

    if args.per_recording:
        if not per_recording:
            raise RuntimeError("No per-recording histograms were computed")
        shared_ymax = max(float(hist.max()) for _, _, hin, hout in per_recording for hist in (hin, hout))
        shared_ymax = max(shared_ymax * 1.05, 1e-6)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        for branch, record_id, inline_hist, outline_hist in per_recording:
            safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", record_id)
            output = args.output_dir / f"{branch}_{safe_id}_log_energy.png"
            fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
            ax.stairs(inline_hist, bin_edges, fill=True, alpha=0.52, label="inLine (Speaker A)")
            ax.stairs(outline_hist, bin_edges, fill=True, alpha=0.52, label="outLine (Speaker B)")
            ax.set_xlim(args.db_min, args.db_max)
            ax.set_ylim(0.0, shared_ymax)
            ax.set_title(f"{record_id}: short-time log-energy distribution")
            ax.set_xlabel(f"Frame energy (dB; {args.frame_ms:g} ms Hamming, {args.hop_ms:g} ms hop)")
            ax.set_ylabel("Probability density")
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.savefig(output, dpi=180)
            plt.close(fig)

        print(f"Saved {len(per_recording)} per-recording plots in: {args.output_dir}")
        print(f"Shared axes: dB=[{args.db_min:g}, {args.db_max:g}], density=[0, {shared_ymax:.6g}]")
    else:
        data = {}
        for channel in ("inLine", "outLine"):
            if not pooled_energy[channel]:
                raise RuntimeError(f"No energy frames collected for {channel}")
            data[channel] = np.concatenate(pooled_energy[channel])

        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        ax.hist(data["inLine"], bins=bin_edges, range=(args.db_min, args.db_max), density=True, alpha=0.58, label="inLine (Speaker A)")
        ax.hist(data["outLine"], bins=bin_edges, range=(args.db_min, args.db_max), density=True, alpha=0.58, label="outLine (Speaker B)")
        title = args.key or f"{args.corpus} {args.split}"
        ax.set_title(f"{title}: short-time log-energy distribution")
        ax.set_xlim(args.db_min, args.db_max)
        ax.set_xlabel(f"Frame energy (dB; {args.frame_ms:g} ms Hamming, {args.hop_ms:g} ms hop)")
        ax.set_ylabel("Probability density")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.savefig(args.output, dpi=180)
        plt.close(fig)
        print(f"Saved plot: {args.output}")

    print(f"Pairs processed: {len(pairs) - len(skipped)}/{len(pairs)}; skipped: {len(skipped)}")


if __name__ == "__main__":
    main()
