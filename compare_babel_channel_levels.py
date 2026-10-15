#!/usr/bin/env python3
"""Compare decoded inLine/outLine RMS and peak levels with per-record progress."""

import argparse
import math
import re
from pathlib import Path

import torch
import torchaudio


def channel_pairs(audio_dir: Path):
    suffix = re.compile(r"^(?P<key>.+)_(?P<channel>inline|outline)$", re.IGNORECASE)
    channels = {"inline": {}, "outline": {}}
    for path in sorted(audio_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".sph", ".wav"}:
            continue
        match = suffix.match(path.stem)
        if match:
            channels[match.group("channel").lower()].setdefault(match.group("key"), path)
    return [
        (key, channels["inline"][key], channels["outline"][key])
        for key in sorted(channels["inline"].keys() & channels["outline"].keys())
    ]


def load_signal(path: Path, target_rate: int):
    waveform, sample_rate = torchaudio.load(str(path))
    waveform = waveform.float()
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != target_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_rate)
    samples = waveform.flatten()
    rms = samples.square().mean().sqrt().item()
    peak = samples.abs().max().item()
    return samples, samples.numel() / target_rate, rms, peak


def read_active_segments(rttm_path: Path):
    segments = {"inline": [], "outline": []}
    with rttm_path.open("r", encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 8 or fields[0] != "SPEAKER":
                continue
            speaker = fields[7].lower()
            channel = "inline" if speaker.endswith("_inline") else "outline" if speaker.endswith("_outline") else None
            if channel is None:
                continue
            start = float(fields[3])
            end = start + float(fields[4])
            segments[channel].append((start, end))
    return segments


def active_rms(samples, segments, sample_rate: int):
    chunks = []
    sample_count = 0
    for start, end in segments:
        first = max(0, int(start * sample_rate))
        last = min(samples.numel(), int(end * sample_rate))
        if last > first:
            chunk = samples[first:last]
            chunks.append(chunk)
            sample_count += chunk.numel()
    if not chunks:
        return 0.0, 0.0
    active_samples = torch.cat(chunks)
    return active_samples.square().mean().sqrt().item(), sample_count / sample_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--corpus", default="IARPA_BABEL_BP_101")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--branch", choices=["all", "conversational", "scripted"], default="all")
    parser.add_argument("--key", default=None, help="Optional single recording ID to inspect.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--rttm-root", type=Path, default=None, help="Optional reference RTTM root for speech-only RMS.")
    args = parser.parse_args()

    branches = ("conversational", "scripted") if args.branch == "all" else (args.branch,)
    pairs = []
    for branch in branches:
        audio_dir = args.babel_root / args.corpus / branch / args.split / "audio"
        if audio_dir.is_dir():
            pairs.extend((branch, *pair) for pair in channel_pairs(audio_dir))

    if args.key:
        pairs = [pair for pair in pairs if pair[1] == args.key]
    if not pairs:
        raise SystemExit("No matching inLine/outLine pairs found.")

    print(f"Found {len(pairs)} channel pairs; processing at {args.sample_rate} Hz.", flush=True)
    differences = []
    for index, (branch, key, in_path, out_path) in enumerate(pairs, 1):
        print(f"[{index}/{len(pairs)}] {branch}/{key}: decoding channels", flush=True)
        samples_in, duration_in, rms_in, peak_in = load_signal(in_path, args.sample_rate)
        samples_out, duration_out, rms_out, peak_out = load_signal(out_path, args.sample_rate)
        difference_db = 20.0 * math.log10(max(rms_out, 1e-12) / max(rms_in, 1e-12))
        differences.append(difference_db)
        print(
            f"    duration in/out={duration_in:.2f}/{duration_out:.2f}s; "
            f"RMS in/out={rms_in:.6f}/{rms_out:.6f}; "
            f"peak in/out={peak_in:.4f}/{peak_out:.4f}; "
            f"outLine-minus-inLine RMS={difference_db:+.2f} dB",
            flush=True,
        )

        if args.rttm_root is not None:
            rttm = args.rttm_root / args.corpus / args.split / "rttm" / f"{key}.rttm"
            if not rttm.is_file() and args.corpus == "IARPA_BABEL_OP1_103" and key.startswith("BABEL_OP1_103_"):
                alias = key.replace("BABEL_OP1_103_", "BABEL_BP_103_", 1)
                rttm = args.rttm_root / args.corpus / args.split / "rttm" / f"{alias}.rttm"
            if not rttm.is_file():
                print(f"    no matching RTTM for speech-only RMS: {rttm}", flush=True)
            else:
                segments = read_active_segments(rttm)
                active_in, active_in_duration = active_rms(samples_in, segments["inline"], args.sample_rate)
                active_out, active_out_duration = active_rms(samples_out, segments["outline"], args.sample_rate)
                active_difference = 20.0 * math.log10(max(active_out, 1e-12) / max(active_in, 1e-12))
                print(
                    f"    speech-only RMS in/out={active_in:.6f}/{active_out:.6f}; "
                    f"active durations={active_in_duration:.2f}/{active_out_duration:.2f}s; "
                    f"outLine-minus-inLine={active_difference:+.2f} dB",
                    flush=True,
                )

    differences.sort()
    print(
        f"Summary: outLine quieter in {sum(x < 0 for x in differences)}/{len(differences)} pairs; "
        f"median outLine-minus-inLine RMS={differences[len(differences)//2]:+.2f} dB",
        flush=True,
    )


if __name__ == "__main__":
    main()
