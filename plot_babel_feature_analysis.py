#!/usr/bin/env python3
"""Raw log-mel spectra (speech vs non-speech) for one recording, and segment-level feature t-SNE across corpora.

Features approximate the WeSpeaker front end: Kaldi fbank, 80 mel bins, 25 ms window, 10 ms shift,
Hamming window, 16 kHz, waveform scaled to int16 range. Segments are 3 s windows taken from the
reference speech of each speaker's own channel.
"""

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio

from plot_babel_fbank_tsne import embed_2d, load_channel, speech_frame_mask
from visualize_babel_diarization import find_audio_pair, read_rttm

SAMPLE_RATE = 16000
WINDOW_FRAMES = 300  # 3 s at a 10 ms shift


def raw_fbank(waveform: torch.Tensor) -> np.ndarray:
    return torchaudio.compliance.kaldi.fbank(
        waveform * 32768,
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        dither=0.0,
        sample_frequency=SAMPLE_RATE,
        window_type="hamming",
    ).numpy()


def mel_center_hz(num_bins: int = 80, low: float = 20.0, high: float = 8000.0) -> np.ndarray:
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    inverse = lambda m: 700.0 * (np.exp(m / 1127.0) - 1.0)
    edges = np.linspace(mel(low), mel(high), num_bins + 2)
    return inverse(edges[1:-1])


def load_recording(babel_root: Path, rttm_root: Path, corpus: str, split: str, record_id: str):
    audio_id = record_id.replace("BABEL_BP_103_", "BABEL_OP1_103_", 1) if corpus == "IARPA_BABEL_OP1_103" else record_id
    _, inline_path, outline_path = find_audio_pair(babel_root, corpus, split, audio_id)
    turns = read_rttm(rttm_root / corpus / split / "rttm" / f"{record_id}.rttm")
    channels = {}
    for channel, path in (("inLine", inline_path), ("outLine", outline_path)):
        waveform, _ = load_channel(path, SAMPLE_RATE)
        feats = raw_fbank(waveform)
        segments = [(s, e) for s, e, speaker in turns if speaker.lower().endswith(channel.lower())]
        channels[channel] = (feats, speech_frame_mask(len(feats), segments))
    return channels


def sample_windows(feats: np.ndarray, mask: np.ndarray, count: int, rng: random.Random):
    """Non-overlapping 3 s windows whose frames are at least 80 percent reference speech."""
    cumulative = np.concatenate([[0], np.cumsum(mask)])
    if len(mask) < WINDOW_FRAMES:
        return []
    speech_fraction = (cumulative[WINDOW_FRAMES:] - cumulative[:-WINDOW_FRAMES]) / WINDOW_FRAMES
    candidates = list(np.where(speech_fraction >= 0.8)[0])
    rng.shuffle(candidates)
    chosen = []
    for start in candidates:
        if all(abs(start - other) >= WINDOW_FRAMES for other in chosen):
            chosen.append(start)
        if len(chosen) == count:
            break
    return [feats[s:s + WINDOW_FRAMES] for s in chosen]


def knn_purity(features: np.ndarray, labels, k: int = 10):
    z = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
    squares = (z ** 2).sum(axis=1)
    dist = squares[:, None] + squares[None, :] - 2.0 * z @ z.T
    np.fill_diagonal(dist, np.inf)
    neighbours = np.argpartition(dist, k, axis=1)[:, :k]
    labels = np.asarray(labels)
    purity = float((labels[neighbours] == labels[:, None]).mean())
    _, counts = np.unique(labels, return_counts=True)
    chance = float(((counts / len(labels)) ** 2).sum())
    return purity, chance


def plot_raw_spectrum(channels, title: str, output: Path):
    hz = mel_center_hz()
    colors = {"inLine": "#3569a8", "outLine": "#c4622d"}
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for channel, (feats, mask) in channels.items():
        for name, frames, style in (("speech", feats[mask], "-"), ("non-speech", feats[~mask], "--")):
            if len(frames) == 0:
                continue
            median = np.median(frames, axis=0)
            ax.plot(hz, median, style, color=colors[channel], label=f"{channel} {name} ({len(frames)} frames)")
            if name == "speech":
                ax.fill_between(hz, np.percentile(frames, 10, axis=0), np.percentile(frames, 90, axis=0),
                                color=colors[channel], alpha=0.15)
    ax.axvline(4000, color="gray", linestyle=":", label="4 kHz (Nyquist of 8 kHz source)")
    ax.set_xlabel("Mel bin center frequency (Hz)")
    ax.set_ylabel("Log-mel energy (raw, no mean subtraction)")
    ax.set_title(title, loc="left")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--rttm-root", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--focus-corpus", default="IARPA_BABEL_BP_106")
    parser.add_argument("--focus-record", default="BABEL_BP_106_61385_20120227_200049")
    parser.add_argument("--recordings-per-corpus", type=int, default=3)
    parser.add_argument("--windows-per-channel", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    focus = load_recording(args.babel_root, args.rttm_root, args.focus_corpus, args.split, args.focus_record)
    plot_raw_spectrum(
        focus,
        f"{args.focus_corpus} / {args.focus_record}: median log-mel by frame type "
        "(shaded: 10th-90th percentile of speech frames)",
        args.out_dir / "feature_raw_spectrum.png",
    )
    print("Saved raw spectrum figure")

    corpora = sorted(p.name for p in args.rttm_root.iterdir() if p.is_dir() and p.name != "IARPA_BABEL_BP_101")
    raw_rows, std_rows, channel_labels, corpus_labels, record_labels = [], [], [], [], []
    for corpus in corpora:
        records = sorted(p.stem for p in (args.rttm_root / corpus / args.split / "rttm").glob("*.rttm"))
        for record_id in rng.sample(records, min(args.recordings_per_corpus, len(records))):
            try:
                channels = load_recording(args.babel_root, args.rttm_root, corpus, args.split, record_id)
            except Exception as error:
                print(f"[skip] {corpus}/{record_id}: {error}")
                continue
            for channel, (feats, mask) in channels.items():
                for window in sample_windows(feats, mask, args.windows_per_channel, rng):
                    raw_rows.append(np.concatenate([window.mean(axis=0), window.std(axis=0)]))
                    std_rows.append(window.std(axis=0))
                    channel_labels.append(channel)
                    corpus_labels.append(corpus.replace("IARPA_", "").replace("BABEL_", ""))
                    record_labels.append(f"{corpus}/{record_id}")
        print(f"[done] {corpus}: {len(raw_rows)} windows so far", flush=True)

    variants = [
        ("raw log-mel: mean + std per 3 s window (160-d)", np.array(raw_rows)),
        ("std only: what remains after mean subtraction (80-d)", np.array(std_rows)),
    ]
    label_sets = [("channel", channel_labels), ("language", corpus_labels), ("recording", record_labels)]
    corpus_names = sorted(set(corpus_labels))
    corpus_colors = {name: plt.cm.hsv(i / len(corpus_names)) for i, name in enumerate(corpus_names)}
    record_names = sorted(set(record_labels))
    record_colors = {name: plt.cm.hsv(i / len(record_names)) for i, name in enumerate(record_names)}

    fig, axes = plt.subplots(2, 3, figsize=(20, 12), constrained_layout=True)
    print(f"\n{len(raw_rows)} windows, {len(corpus_names)} languages, {len(record_names)} recordings")
    print(f"{'features':<56}{'label':<11}{'kNN purity':>11}{'chance':>8}")
    for row, (variant_name, features) in enumerate(variants):
        coords, method = embed_2d((features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8), args.seed)
        for col, (label_name, labels) in enumerate(label_sets):
            purity, chance = knn_purity(features, labels)
            print(f"{variant_name:<56}{label_name:<11}{purity:>11.3f}{chance:>8.3f}")
            ax = axes[row, col]
            if label_name == "channel":
                palette = {"inLine": "#3569a8", "outLine": "#c4622d"}
            elif label_name == "language":
                palette = corpus_colors
            else:
                palette = record_colors
            ax.scatter(coords[:, 0], coords[:, 1], s=8, alpha=0.7, c=[palette[l] for l in labels])
            ax.set_title(f"{method}, colored by {label_name}\n{variant_name}\n"
                         f"10-NN purity {purity:.2f} (chance {chance:.2f})", loc="left", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            if label_name == "channel":
                for name, color in palette.items():
                    ax.scatter([], [], color=color, label=name)
                ax.legend(markerscale=2)
            elif label_name == "language" and row == 0:
                for name in corpus_names:
                    ax.scatter([], [], color=corpus_colors[name], label=name)
                ax.legend(ncol=2, fontsize=6, markerscale=1.5, loc="best")
    fig.savefig(args.out_dir / "feature_segment_tsne.png", dpi=140)
    print(f"Saved: {args.out_dir / 'feature_segment_tsne.png'}")


if __name__ == "__main__":
    main()
