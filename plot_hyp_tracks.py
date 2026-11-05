#!/usr/bin/env python3
"""Hypothesis-track figures: VAD-derived reference vs baseline and fine-tuned hypotheses (dev), no audio needed.

Each row has the inLine speaker in the upper lane (blue) and the outLine speaker in the lower lane (orange).
Hypothesis speakers are mapped to the two reference channels by best overlap over the whole recording
(the DER mapping); any extra hypothesis speaker is drawn in a thin gray strip at the bottom.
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

from analyze_confusion import CHANNELS, FPS, activity, best_mapping, read_segments

COLORS = {"inLine": "#3569a8", "outLine": "#c4622d", "other": "#888888"}
LANES = {"inLine": (0.55, 0.45), "outLine": (0.10, 0.45), "other": (0.0, 0.10)}  # (y0, height)


def hyp_lanes(ref_segments, hyp_segments):
    """Return {lane: [(start, end), ...]} for a hypothesis, mapped onto the reference channels."""
    ends = [e for _, e, _ in ref_segments] + [e for _, e, _ in hyp_segments]
    frames = int(max(ends) * FPS) + 2
    ref_labels = [next((l for _, _, l in ref_segments if l.lower().endswith(c.lower())), None) for c in CHANNELS]
    R = np.zeros((2, frames), bool)
    for i, label in enumerate(ref_labels):
        if label is not None:
            R[i] = activity([s for s in ref_segments if s[2] == label], [label], frames)[0]
    labels = sorted({l for _, _, l in hyp_segments})
    H = activity(hyp_segments, labels, frames)
    overlap = np.array([[(R[i] & H[j]).sum() for j in range(len(labels))] for i in range(2)])
    mapping = best_mapping(overlap)
    lanes = {"inLine": [], "outLine": [], "other": []}
    for s, e, label in hyp_segments:
        j = labels.index(label)
        lane = "inLine" if mapping[0] == j else "outLine" if mapping[1] == j else "other"
        lanes[lane].append((s, e))
    return lanes


def ref_lanes(ref_segments):
    lanes = {"inLine": [], "outLine": [], "other": []}
    for s, e, label in ref_segments:
        lanes["inLine" if label.lower().endswith("inline") else "outLine"].append((s, e))
    return lanes


def draw_row(ax, lanes, start, end):
    for lane, segments in lanes.items():
        y0, height = LANES[lane]
        clipped = [(max(s, start), min(e, end) - max(s, start)) for s, e in segments if e > start and s < end]
        ax.broken_barh(clipped, (y0, height), facecolors=COLORS[lane])
    ax.axhline(0.55, color="white", linewidth=0.8)
    ax.axhline(0.10, color="white", linewidth=0.6)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.775, 0.325])
    ax.set_yticklabels(["in", "out"], fontsize=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--records", nargs="+", required=True, help="corpus/record_id (audio id)")
    parser.add_argument("--confusion-csv", type=Path, default=None)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    confusion = {}
    if args.confusion_csv and args.confusion_csv.is_file():
        with open(args.confusion_csv) as handle:
            for row in csv.DictReader(handle):
                confusion[row["record"]] = row

    for entry in args.records:
        corpus, record_id = entry.split("/")
        if corpus == "IARPA_BABEL_BP_101":
            base_dir = args.project_dir / "bp101_vadref_baseline_dev_hyp_rttm"
            ft_dir = args.project_dir / "bp101_vadref_finetune_100pct_bs16_dev_hyp_rttm"
        else:
            base_dir = args.project_dir / f"{corpus}_vadref_baseline_dev_hyp_rttm"
            ft_dir = args.project_dir / f"{corpus}_vadref_perlang_finetuned_dev_hyp_rttm"
        ref_segments = read_segments(ft_dir / f"{record_id}.ref.rttm")
        rows = [("VAD-derived ref", ref_lanes(ref_segments))]
        for name, directory, tag in (("baseline", base_dir, "base"), ("fine-tuned", ft_dir, "ft")):
            lanes = hyp_lanes(ref_segments, read_segments(directory / f"{record_id}.hyp.rttm"))
            info = confusion.get(record_id)
            if info:
                name += f"\nconfusion {100 * float(info[f'{tag}_conf_s']) / float(info[f'{tag}_ref_s']):.1f}%"
            rows.append((name, lanes))

        end = args.start + args.duration
        fig, axes = plt.subplots(len(rows), 1, figsize=(16, 4.6), sharex=True, constrained_layout=True)
        for ax, (name, lanes) in zip(axes, rows):
            draw_row(ax, lanes, args.start, end)
            ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
            ax.grid(axis="x", alpha=0.25)
        axes[0].set_title(f"{record_id} ({corpus}), {args.start:.0f}-{end:.0f} s", loc="left", fontsize=10)
        axes[0].legend(handles=[Patch(color=COLORS["inLine"], label="inLine (upper lane; hypothesis speaker mapped to inLine)"),
                                Patch(color=COLORS["outLine"], label="outLine (lower lane)"),
                                Patch(color=COLORS["other"], label="extra hypothesis speaker (bottom strip)")],
                       loc="upper right", fontsize=7, ncol=3)
        axes[-1].set_xlim(args.start, end)
        axes[-1].xaxis.set_major_locator(MultipleLocator(10))
        axes[-1].xaxis.set_minor_locator(MultipleLocator(5))
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(args.out_dir / f"hyp_tracks_{record_id}.png", dpi=130)
        plt.close(fig)
        print(f"[done] {entry}", flush=True)


if __name__ == "__main__":
    main()
