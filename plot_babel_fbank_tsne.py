#!/usr/bin/env python3
"""t-SNE and mean spectrum of 80-dim log-mel features from reference speech segments, one channel at a time.

Features approximate the WeSpeaker front end: Kaldi fbank, 80 mel bins, 25 ms window, 10 ms shift,
Hamming window, 16 kHz, waveform scaled to int16 range, per-channel mean subtraction.
"""

import argparse
import random
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio

from visualize_babel_diarization import find_audio_pair, read_rttm

FRAME_SHIFT = 0.010
FRAME_LENGTH = 0.025


def load_channel(path: Path, sample_rate: int):
    waveform, source_rate = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    return waveform, source_rate


def fbank_frames(waveform: torch.Tensor, sample_rate: int) -> np.ndarray:
    feats = torchaudio.compliance.kaldi.fbank(
        waveform * 32768,
        num_mel_bins=80,
        frame_length=FRAME_LENGTH * 1000,
        frame_shift=FRAME_SHIFT * 1000,
        dither=0.0,
        sample_frequency=sample_rate,
        window_type="hamming",
    )
    return (feats - feats.mean(dim=0, keepdim=True)).numpy()


def speech_frame_mask(num_frames: int, segments) -> np.ndarray:
    centers = np.arange(num_frames) * FRAME_SHIFT + FRAME_LENGTH / 2
    mask = np.zeros(num_frames, bool)
    for start, end in segments:
        mask |= (centers >= start) & (centers < end)
    return mask


def embed_2d(features: np.ndarray, seed: int):
    try:
        from sklearn.manifold import TSNE
        return TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(features), "t-SNE"
    except ImportError:
        centered = torch.from_numpy(features - features.mean(axis=0))
        _, _, v = torch.pca_lowrank(centered, q=2)
        return (centered @ v[:, :2]).numpy(), "PCA (scikit-learn not installed)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--rttm-root", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--corpus", default=None, help="Default: random corpus other than BP_101.")
    parser.add_argument("--record-id", default=None, help="RTTM record id; default: random.")
    parser.add_argument("--seed", type=int, default=None, help="Seed for the random choices; default: nondeterministic.")
    parser.add_argument("--frames-per-speaker", type=int, default=3000)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    corpus = args.corpus
    if corpus is None:
        corpora = sorted(p.name for p in args.rttm_root.iterdir() if p.is_dir() and p.name != "IARPA_BABEL_BP_101")
        corpus = rng.choice(corpora)
    rttm_dir = args.rttm_root / corpus / args.split / "rttm"
    record_id = args.record_id or rng.choice(sorted(p.stem for p in rttm_dir.glob("*.rttm")))
    audio_id = record_id.replace("BABEL_BP_103_", "BABEL_OP1_103_", 1) if corpus == "IARPA_BABEL_OP1_103" else record_id
    print(f"Corpus: {corpus}  Record: {record_id}  Split: {args.split}")

    branch, inline_path, outline_path = find_audio_pair(args.babel_root, corpus, args.split, audio_id)
    turns = read_rttm(rttm_dir / f"{record_id}.rttm")

    colors = {"inLine": "#3569a8", "outLine": "#c4622d"}
    per_speaker = {}
    for channel, path in (("inLine", inline_path), ("outLine", outline_path)):
        waveform, source_rate = load_channel(path, args.sample_rate)
        feats = fbank_frames(waveform, args.sample_rate)
        segments = [(s, e) for s, e, speaker in turns if speaker.lower().endswith(channel.lower())]
        mask = speech_frame_mask(len(feats), segments)
        speech = feats[mask]
        speech_seconds = sum(e - s for s, e in segments)
        print(f"{channel}: source rate {source_rate} Hz, {len(feats)} frames, {mask.sum()} speech frames "
              f"({speech_seconds:.1f} s of reference speech in {len(segments)} segments)")
        per_speaker[channel] = speech

    rs = np.random.RandomState(0 if args.seed is None else args.seed)
    sampled = {}
    for channel, speech in per_speaker.items():
        count = min(args.frames_per_speaker, len(speech))
        sampled[channel] = speech[rs.choice(len(speech), count, replace=False)]

    stacked = np.concatenate([sampled["inLine"], sampled["outLine"]])
    labels = np.array(["inLine"] * len(sampled["inLine"]) + ["outLine"] * len(sampled["outLine"]))
    coords, method = embed_2d(stacked, 0 if args.seed is None else args.seed)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
    for channel in ("inLine", "outLine"):
        sel = labels == channel
        axes[0].scatter(coords[sel, 0], coords[sel, 1], s=4, alpha=0.45, color=colors[channel],
                        label=f"{channel} ({sel.sum()} frames)")
    axes[0].set_title(f"{method} of 80-dim log-mel frames (reference speech, own channel)", loc="left")
    axes[0].legend(markerscale=4)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    for channel, speech in per_speaker.items():
        mean, std = speech.mean(axis=0), speech.std(axis=0)
        bins = np.arange(80)
        axes[1].plot(bins, mean, color=colors[channel], label=channel)
        axes[1].fill_between(bins, mean - std, mean + std, color=colors[channel], alpha=0.2)
    axes[1].set_title("Mean log-mel per bin (mean-subtracted per channel), +/- 1 std", loc="left")
    axes[1].set_xlabel("Mel bin (0 = lowest frequency, 79 = 8 kHz)")
    axes[1].set_ylabel("Log-mel value")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.suptitle(f"{corpus} / {record_id} ({branch})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
