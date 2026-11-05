#!/usr/bin/env python3
"""Compare pyannote VAD, Silero VAD and WebRTC VAD on single Babel channels against existing references.

For each recording: per-channel speech masks at 10 ms resolution for the three VADs and the two
references (original transcript RTTM, VAD-derived RTTM), frame-level precision/recall/F1 between them,
cross-channel speech overlap (a bleed indicator), and a timeline figure.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from make_babel_vad_rttm import annotation_segments, load_pipeline
from plot_babel_fbank_tsne import load_channel
from visualize_babel_diarization import find_audio_pair, read_rttm

FRAME = 0.01
CHANNELS = ("inLine", "outLine")
DEFAULT_RECORDS = [
    "IARPA_BABEL_BP_101/BABEL_BP_101_76192_20111102_164411",
    "IARPA_BABEL_BP_101/BABEL_BP_101_95120_20111120_194049",
    "IARPA_BABEL_BP_106/BABEL_BP_106_61385_20120227_200049",
]


def flags_to_segments(flags, step, min_gap=0.1, min_dur=0.06):
    segments, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            segments.append((start * step, i * step))
            start = None
    if start is not None:
        segments.append((start * step, len(flags) * step))
    merged = []
    for s, e in segments:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s >= min_dur]


def webrtc_segments(samples: np.ndarray, sample_rate: int, mode: int):
    import webrtcvad
    vad = webrtcvad.Vad(mode)
    frame = int(sample_rate * 0.03)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    flags = [vad.is_speech(pcm[i:i + frame].tobytes(), sample_rate) for i in range(0, len(pcm) - frame + 1, frame)]
    return flags_to_segments(flags, 0.03)


def silero_segments(samples: np.ndarray, sample_rate: int, model):
    from silero_vad import get_speech_timestamps
    stamps = get_speech_timestamps(
        torch.from_numpy(samples.astype(np.float32)), model,
        sampling_rate=sample_rate, return_seconds=True, min_speech_duration_ms=100,
    )
    return [(t["start"], t["end"]) for t in stamps]


def to_mask(segments, frames: int) -> np.ndarray:
    mask = np.zeros(frames, bool)
    for s, e in segments:
        mask[int(round(s / FRAME)):int(round(e / FRAME))] = True
    return mask


def prf(x: np.ndarray, y: np.ndarray):
    inter = float((x & y).sum())
    p = inter / x.sum() if x.sum() else 0.0
    r = inter / y.sum() if y.sum() else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--orig-rttm-root", type=Path, required=True)
    parser.add_argument("--vad-rttm-root", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--records", nargs="+", default=DEFAULT_RECORDS, help="corpus/record_id")
    parser.add_argument("--webrtc-mode", type=int, default=2)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import silero_vad
    from pyannote.audio import Pipeline
    silero_model = silero_vad.load_silero_vad()
    pyannote_vad = load_pipeline(Pipeline, "pyannote/voice-activity-detection", None)

    names = ["pyannote (raw)", "silero (8 kHz)", f"webrtc (mode {args.webrtc_mode})"]
    ref_names = ["orig ref", "VAD-derived ref"]
    summary = []

    for entry in args.records:
        corpus, record_id = entry.split("/")
        # record_id is the audio id; OP1_103 originals are keyed BABEL_BP_103_*.
        audio_id = record_id
        orig_id = record_id.replace("BABEL_OP1_103_", "BABEL_BP_103_", 1) if corpus == "IARPA_BABEL_OP1_103" else record_id
        _, inline_path, outline_path = find_audio_pair(args.babel_root, corpus, args.split, audio_id)
        ref_turns = {
            "orig ref": read_rttm(args.orig_rttm_root / corpus / args.split / "rttm" / f"{orig_id}.rttm"),
            "VAD-derived ref": read_rttm(args.vad_rttm_root / corpus / args.split / "rttm" / f"{record_id}.rttm"),
        }
        masks = {}   # (name, channel) -> bool mask
        segs = {}    # (name, channel) -> segments
        envelopes = {}
        frames = 0
        for channel, path in zip(CHANNELS, (inline_path, outline_path)):
            wave16, _ = load_channel(path, 16000)
            wave8, _ = load_channel(path, 8000)
            frames = max(frames, int(wave16.shape[1] / 16000 / FRAME) + 1)
            detected = {
                names[0]: annotation_segments(pyannote_vad({"waveform": wave16, "sample_rate": 16000, "uri": f"{record_id}_{channel}"})),
                names[1]: silero_segments(wave8[0].numpy(), 8000, silero_model),
                names[2]: webrtc_segments(wave8[0].numpy(), 8000, args.webrtc_mode),
            }
            for ref_name in ref_names:
                detected[ref_name] = [(s, e) for s, e, spk in ref_turns[ref_name] if spk.lower().endswith(channel.lower())]
            for name, segments in detected.items():
                segs[(name, channel)] = segments
            first, last = int(args.start * 16000), int((args.start + args.duration) * 16000)
            excerpt = wave16[0, first:last].numpy()
            size = 160
            usable = len(excerpt) // size * size
            blocks = excerpt[:usable].reshape(-1, size)
            envelopes[channel] = (args.start + (np.arange(len(blocks)) + 0.5) * 0.01, blocks.min(axis=1), blocks.max(axis=1))
        for key, segments in segs.items():
            masks[key] = to_mask(segments, frames)

        print(f"\n=== {corpus}/{record_id} ({frames * FRAME:.0f} s) ===")
        print(f"{'source':<20}{'speech s (in+out)':>18}{'both-ch s':>10} | F1 vs: " + "".join(f"{n:>17}" for n in ["pyannote (raw)"] + ref_names))
        for name in names + ref_names:
            both_in = np.concatenate([masks[(name, c)] for c in CHANNELS])
            speech = both_in.sum() * FRAME
            overlap = (masks[(name, "inLine")] & masks[(name, "outLine")]).sum() * FRAME
            f1s = []
            for target in ["pyannote (raw)"] + ref_names:
                target_mask = np.concatenate([masks[(target, c)] for c in CHANNELS])
                f1s.append(prf(both_in, target_mask)[2])
            print(f"{name:<20}{speech:>18.1f}{overlap:>10.1f} |        " + "".join(f"{f:>17.3f}" for f in f1s))
            summary.append((name, speech, overlap, f1s))

        fig, axes = plt.subplots(12, 1, figsize=(16, 13), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1, 1, 1, 1, 1] * 2}, constrained_layout=True)
        colors = {"inLine": "#3569a8", "outLine": "#c4622d"}
        row = 0
        for channel in CHANNELS:
            t, low, high = envelopes[channel]
            axes[row].fill_between(t, low, high, color=colors[channel], alpha=0.85)
            axes[row].set_ylabel(f"{channel}", fontsize=8)
            axes[row].set_title(f"{record_id} ({corpus}), {channel}", loc="left", fontsize=9)
            row += 1
            for name in ref_names + names:
                clipped = [(max(s, args.start), min(e, args.start + args.duration) - max(s, args.start))
                           for s, e in segs[(name, channel)] if e > args.start and s < args.start + args.duration]
                axes[row].broken_barh(clipped, (0, 1), facecolors=colors[channel])
                axes[row].set_ylim(0, 1); axes[row].set_yticks([])
                axes[row].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
                row += 1
        axes[-1].set_xlim(args.start, args.start + args.duration)
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(args.out_dir / f"vad_compare_{record_id}.png", dpi=130)
        plt.close(fig)

    print("\n=== mean over recordings ===")
    print(f"{'source':<20}{'speech s':>10}{'both-ch s':>10} | F1 vs: " + "".join(f"{n:>17}" for n in ["pyannote (raw)"] + ref_names))
    for name in names + ref_names:
        rows = [r for r in summary if r[0] == name]
        f1_mean = np.mean([r[3] for r in rows], axis=0)
        print(f"{name:<20}{np.mean([r[1] for r in rows]):>10.1f}{np.mean([r[2] for r in rows]):>10.1f} |        " + "".join(f"{f:>17.3f}" for f in f1_mean))


if __name__ == "__main__":
    main()
