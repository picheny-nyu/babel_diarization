#!/usr/bin/env python3
"""Plot mixed Babel audio with reference and hypothesis RTTM speaker turns."""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torchaudio


def find_audio_pair(babel_root: Path, corpus: str, split: str, record_id: str):
    suffix = re.compile(r"^(?P<key>.+)_(?P<channel>inline|outline)$", re.IGNORECASE)
    for branch in ("conversational", "scripted"):
        audio_dir = babel_root / corpus / branch / split / "audio"
        found = {}
        if not audio_dir.is_dir():
            continue
        for path in audio_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".sph", ".wav"}:
                continue
            match = suffix.match(path.stem)
            if match and match.group("key") == record_id:
                found[match.group("channel").lower()] = path
        if "inline" in found and "outline" in found:
            return branch, found["inline"], found["outline"]
    raise FileNotFoundError(f"Could not find both audio channels for {record_id}")


def load_mixed_waveform(inline_path: Path, outline_path: Path, sample_rate: int):
    waveforms = []
    for path in (inline_path, outline_path):
        waveform, source_rate = torchaudio.load(str(path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if source_rate != sample_rate:
            waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
        waveforms.append(waveform[0])
    common_length = min(w.numel() for w in waveforms)
    return waveforms[0][:common_length] + waveforms[1][:common_length]


def read_rttm(path: Path):
    turns = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 8 or fields[0] != "SPEAKER":
                continue
            start = float(fields[3])
            duration = float(fields[4])
            speaker = fields[7]
            turns.append((start, start + duration, speaker))
    return turns


def clipped_turns(turns, start, end):
    return [
        (max(turn_start, start), min(turn_end, end), speaker)
        for turn_start, turn_end, speaker in turns
        if turn_end > start and turn_start < end
    ]


def plot_turns(ax, turns, start, end, title):
    turns = clipped_turns(turns, start, end)
    speakers = sorted({speaker for _, _, speaker in turns})
    if not speakers:
        ax.text(0.5, 0.5, "No turns in selected interval", ha="center", va="center", transform=ax.transAxes)
        ax.set_yticks([])
        ax.set_title(title, loc="left")
        ax.set_xlim(start, end)
        return

    colors = plt.get_cmap("tab10")
    speaker_y = {speaker: index for index, speaker in enumerate(speakers)}
    for speaker, y in speaker_y.items():
        segments = [
            (turn_start, turn_end - turn_start)
            for turn_start, turn_end, label in turns
            if label == speaker
        ]
        ax.broken_barh(segments, (y - 0.35, 0.7), facecolors=colors(y % 10))

    labels = [speaker.rsplit("_", 1)[-1] if speaker.endswith(("_inLine", "_outLine")) else speaker for speaker in speakers]
    ax.set_yticks(range(len(speakers)), labels=labels)
    ax.set_ylim(-0.7, len(speakers) - 0.3)
    ax.set_xlim(start, end)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", alpha=0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--rttm-root", type=Path, required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--hypothesis-rttm", type=Path, required=True)
    parser.add_argument("--reference-rttm", type=Path, default=None)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--envelope-ms", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.start < 0 or args.duration <= 0:
        parser.error("--start must be nonnegative and --duration must be positive")

    reference_path = args.reference_rttm
    if reference_path is None:
        reference_path = args.rttm_root / args.corpus / args.split / "rttm" / f"{args.record_id}.rttm"
        if not reference_path.is_file() and args.corpus == "IARPA_BABEL_OP1_103" and args.record_id.startswith("BABEL_OP1_103_"):
            rttm_key = args.record_id.replace("BABEL_OP1_103_", "BABEL_BP_103_", 1)
            reference_path = args.rttm_root / args.corpus / args.split / "rttm" / f"{rttm_key}.rttm"
    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference RTTM not found: {reference_path}")
    if not args.hypothesis_rttm.is_file():
        raise FileNotFoundError(f"Hypothesis RTTM not found: {args.hypothesis_rttm}")

    branch, inline_path, outline_path = find_audio_pair(
        args.babel_root, args.corpus, args.split, args.record_id
    )
    waveform = load_mixed_waveform(inline_path, outline_path, args.sample_rate)
    audio_duration = waveform.numel() / args.sample_rate
    start = min(args.start, audio_duration)
    end = min(start + args.duration, audio_duration)
    first = int(start * args.sample_rate)
    last = int(end * args.sample_rate)
    excerpt = waveform[first:last].numpy()

    envelope_size = max(1, round(args.envelope_ms * args.sample_rate / 1000.0))
    usable = len(excerpt) // envelope_size * envelope_size
    blocks = excerpt[:usable].reshape(-1, envelope_size)
    times = start + (np.arange(len(blocks)) + 0.5) * envelope_size / args.sample_rate

    reference = read_rttm(reference_path)
    hypothesis = read_rttm(args.hypothesis_rttm)

    fig, axes = plt.subplots(
        3, 1, figsize=(15, 8), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.2, 1.2]}, constrained_layout=True,
    )
    axes[0].fill_between(times, blocks.min(axis=1), blocks.max(axis=1), color="#3569a8", alpha=0.8)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(f"{args.record_id} ({branch}), {start:.1f}–{end:.1f} s", loc="left")
    axes[0].grid(axis="x", alpha=0.25)
    plot_turns(axes[1], reference, start, end, "Reference RTTM")
    plot_turns(axes[2], hypothesis, start, end, "Hypothesis RTTM")
    axes[2].set_xlabel("Time (s)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"Saved visualization: {args.output}")
    print(f"Reference RTTM: {reference_path}")
    print(f"Hypothesis RTTM: {args.hypothesis_rttm}")


if __name__ == "__main__":
    main()
