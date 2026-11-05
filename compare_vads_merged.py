#!/usr/bin/env python3
"""Merged-channel overview: summed waveform on top, then one row per source with both channels stacked.

In each source row the inLine segments are drawn in the upper half (blue) and the outLine segments
in the lower half (orange).
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from compare_vads import CHANNELS, silero_segments
from make_babel_vad_rttm import annotation_segments, load_pipeline
from plot_babel_fbank_tsne import load_channel
from visualize_babel_diarization import find_audio_pair, read_rttm

COLORS = {"inLine": "#3569a8", "outLine": "#c4622d"}
SOURCES = ["orig ref", "VAD-derived ref", "pyannote (raw)", "silero (8 kHz)"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--orig-rttm-root", type=Path, required=True)
    parser.add_argument("--vad-rttm-root", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--records", nargs="+", required=True, help="corpus/audio_record_id")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import silero_vad
    from pyannote.audio import Pipeline
    silero_model = silero_vad.load_silero_vad()
    pyannote_vad = load_pipeline(Pipeline, "pyannote/voice-activity-detection", None)

    for entry in args.records:
        corpus, record_id = entry.split("/")
        orig_id = record_id.replace("BABEL_OP1_103_", "BABEL_BP_103_", 1) if corpus == "IARPA_BABEL_OP1_103" else record_id
        try:
            _, inline_path, outline_path = find_audio_pair(args.babel_root, corpus, args.split, record_id)
            ref_turns = {
                "orig ref": read_rttm(args.orig_rttm_root / corpus / args.split / "rttm" / f"{orig_id}.rttm"),
                "VAD-derived ref": read_rttm(args.vad_rttm_root / corpus / args.split / "rttm" / f"{record_id}.rttm"),
            }
        except Exception as error:
            print(f"[skip] {entry}: {error}")
            continue

        segs, waves = {}, []
        for channel, path in zip(CHANNELS, (inline_path, outline_path)):
            wave16, _ = load_channel(path, 16000)
            wave8, _ = load_channel(path, 8000)
            waves.append(wave16[0])
            segs[("pyannote (raw)", channel)] = annotation_segments(
                pyannote_vad({"waveform": wave16, "sample_rate": 16000, "uri": f"{record_id}_{channel}"}))
            segs[("silero (8 kHz)", channel)] = silero_segments(wave8[0].numpy(), 8000, silero_model)
            for name in ("orig ref", "VAD-derived ref"):
                segs[(name, channel)] = [(s, e) for s, e, spk in ref_turns[name] if spk.lower().endswith(channel.lower())]

        length = min(len(w) for w in waves)
        merged = (waves[0][:length] + waves[1][:length]).numpy()
        first, last = int(args.start * 16000), int((args.start + args.duration) * 16000)
        excerpt = merged[first:last]
        size = 160
        usable = len(excerpt) // size * size
        blocks = excerpt[:usable].reshape(-1, size)
        times = args.start + (np.arange(len(blocks)) + 0.5) * 0.01

        fig, axes = plt.subplots(5, 1, figsize=(16, 7), sharex=True,
                                 gridspec_kw={"height_ratios": [2.5, 1, 1, 1, 1]}, constrained_layout=True)
        axes[0].fill_between(times, blocks.min(axis=1), blocks.max(axis=1), color="#444444", alpha=0.85)
        axes[0].set_ylabel("merged\n(in + out)", fontsize=9)
        axes[0].set_title(f"{record_id} ({corpus}), {args.start:.0f}-{args.start + args.duration:.0f} s", loc="left", fontsize=10)
        axes[0].legend(handles=[Patch(color=COLORS[c], label=f"{c} (upper half of each row)" if c == "inLine"
                                      else f"{c} (lower half)") for c in CHANNELS], loc="upper right", fontsize=8, ncol=2)
        for ax, name in zip(axes[1:], SOURCES):
            for channel, y0 in (("inLine", 0.5), ("outLine", 0.0)):
                clipped = [(max(s, args.start), min(e, args.start + args.duration) - max(s, args.start))
                           for s, e in segs[(name, channel)] if e > args.start and s < args.start + args.duration]
                ax.broken_barh(clipped, (y0, 0.5), facecolors=COLORS[channel])
            ax.axhline(0.5, color="white", linewidth=0.8)
            ax.set_ylim(0, 1)
            ax.set_yticks([0.25, 0.75])
            ax.set_yticklabels(["out", "in"], fontsize=6)
            ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
        axes[-1].set_xlim(args.start, args.start + args.duration)
        axes[-1].xaxis.set_major_locator(MultipleLocator(10))
        axes[-1].xaxis.set_minor_locator(MultipleLocator(5))
        for ax in axes:
            ax.grid(axis="x", alpha=0.25)
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(args.out_dir / f"vad_merged_{record_id}.png", dpi=130)
        plt.close(fig)
        print(f"[done] {entry}", flush=True)


if __name__ == "__main__":
    main()
