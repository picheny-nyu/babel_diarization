#!/usr/bin/env python3
"""Hypothesis-track figure with inLine, outLine and summed waveforms on top (needs the audio).

Rows: inLine waveform, outLine waveform (shared amplitude scale), their sum (the model input), then the
VAD-derived reference, baseline hypothesis and fine-tuned hypothesis tracks as in plot_hyp_tracks.py.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from analyze_confusion import read_segments
from plot_babel_fbank_tsne import load_channel
from plot_hyp_tracks import COLORS, draw_row, hyp_lanes, ref_lanes
from visualize_babel_diarization import find_audio_pair

RATE = 16000


def envelope(samples, start, end, block=160):
    excerpt = samples[int(start * RATE):int(end * RATE)]
    usable = len(excerpt) // block * block
    blocks = excerpt[:usable].reshape(-1, block)
    times = start + (np.arange(len(blocks)) + 0.5) * block / RATE
    return times, blocks.min(axis=1), blocks.max(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--records", nargs="+", required=True, help="corpus/audio_record_id")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--confusion-csv", type=Path, default=None)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    confusion = {}
    if args.confusion_csv and args.confusion_csv.is_file():
        with open(args.confusion_csv) as handle:
            confusion = {row["record"]: row for row in csv.DictReader(handle)}

    for entry in args.records:
        corpus, record_id = entry.split("/")
        if corpus == "IARPA_BABEL_BP_101":
            base_dir = args.project_dir / "bp101_vadref_baseline_dev_hyp_rttm"
            ft_dir = args.project_dir / "bp101_vadref_finetune_100pct_bs16_dev_hyp_rttm"
        else:
            base_dir = args.project_dir / f"{corpus}_vadref_baseline_dev_hyp_rttm"
            ft_dir = args.project_dir / f"{corpus}_vadref_perlang_finetuned_dev_hyp_rttm"

        _, inline_path, outline_path = find_audio_pair(args.babel_root, corpus, args.split, record_id)
        wave_in = load_channel(inline_path, RATE)[0][0].numpy()
        wave_out = load_channel(outline_path, RATE)[0][0].numpy()
        length = min(len(wave_in), len(wave_out))
        wave_in, wave_out = wave_in[:length], wave_out[:length]
        wave_sum = wave_in + wave_out

        ref_segments = read_segments(ft_dir / f"{record_id}.ref.rttm")
        rows = [("VAD-derived ref", ref_lanes(ref_segments))]
        for name, directory, tag in (("baseline", base_dir, "base"), ("fine-tuned", ft_dir, "ft")):
            lanes = hyp_lanes(ref_segments, read_segments(directory / f"{record_id}.hyp.rttm"))
            info = confusion.get(record_id)
            if info:
                name += f"\nconfusion {100 * float(info[f'{tag}_conf_s']) / float(info[f'{tag}_ref_s']):.1f}%"
            rows.append((name, lanes))

        end = args.start + args.duration
        fig, axes = plt.subplots(6, 1, figsize=(16, 9.5), sharex=True, constrained_layout=True,
                                 gridspec_kw={"height_ratios": [1.4, 1.4, 1.8, 1, 1, 1]})
        in_env, out_env, sum_env = (envelope(w, args.start, end) for w in (wave_in, wave_out, wave_sum))
        channel_peak = max(np.abs(in_env[2]).max(), np.abs(in_env[1]).max(), np.abs(out_env[2]).max(), np.abs(out_env[1]).max()) * 1.05
        sum_peak = max(np.abs(sum_env[1]).max(), np.abs(sum_env[2]).max()) * 1.05
        for ax, (times, low, high), color, label, limit in (
            (axes[0], in_env, COLORS["inLine"], "inLine", channel_peak),
            (axes[1], out_env, COLORS["outLine"], "outLine", channel_peak),
            (axes[2], sum_env, "#444444", "sum\n(in + out)", sum_peak),
        ):
            ax.fill_between(times, low, high, color=color, alpha=0.85)
            ax.set_ylim(-limit, limit)
            ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
            ax.grid(axis="x", alpha=0.25)
        axes[0].set_title(f"{record_id} ({corpus}), {args.start:.0f}-{end:.0f} s  "
                          "(inLine and outLine share one amplitude scale; the sum has its own)", loc="left", fontsize=10)
        for ax, (name, lanes) in zip(axes[3:], rows):
            draw_row(ax, lanes, args.start, end)
            ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
            ax.grid(axis="x", alpha=0.25)
        axes[0].legend(handles=[Patch(color=COLORS["inLine"], label="inLine (upper lane; hypothesis speaker mapped to inLine)"),
                                Patch(color=COLORS["outLine"], label="outLine (lower lane)"),
                                Patch(color=COLORS["other"], label="extra hypothesis speaker (bottom strip)")],
                       loc="upper right", fontsize=7, ncol=3)
        axes[-1].set_xlim(args.start, end)
        axes[-1].xaxis.set_major_locator(MultipleLocator(10))
        axes[-1].xaxis.set_minor_locator(MultipleLocator(5))
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(args.out_dir / f"hyp_tracks_wave_{record_id}.png", dpi=130)
        plt.close(fig)
        print(f"[done] {entry}", flush=True)


if __name__ == "__main__":
    main()
