#!/usr/bin/env python3
"""Write a Praat TextGrid with four interval tiers from a reference RTTM and a hypothesis RTTM.

Tiers: Reference speaker 1 (inLine), Reference speaker 2 (outLine), Fine-tune speaker 1, Fine-tune speaker 2.
Hypothesis speakers are assigned to the two reference speakers by best total overlap (the DER mapping).
Pure Python; the TextGrid domain is taken from the mixed WAV so both open together in Praat.
"""

import argparse
import itertools
import wave
from pathlib import Path


def read_rttm(path):
    turns = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            start = float(fields[3])
            turns.setdefault(fields[7], []).append((start, start + float(fields[4])))
    return turns


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def overlap(a, b):
    total, j = 0.0, 0
    for s, e in a:
        while j < len(b) and b[j][1] <= s:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            total += max(0.0, min(e, b[k][1]) - max(s, b[k][0]))
            k += 1
    return total


def interval_tier(name, segments, text, xmax):
    segments = [(max(0.0, s), min(xmax, e)) for s, e in merge(segments) if e > 0 and s < xmax]
    boundaries, labels, cursor = [], [], 0.0
    intervals = []
    for s, e in segments:
        if s > cursor:
            intervals.append((cursor, s, ""))
        intervals.append((s, e, text))
        cursor = e
    if cursor < xmax:
        intervals.append((cursor, xmax, ""))
    return name, intervals


def format_tiers(tiers, xmax):
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "",
             "xmin = 0", f"xmax = {xmax:.6f}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for index, (name, intervals) in enumerate(tiers, start=1):
        lines += [f"    item [{index}]:", '        class = "IntervalTier"', f'        name = "{name}"',
                  "        xmin = 0", f"        xmax = {xmax:.6f}", f"        intervals: size = {len(intervals)}"]
        for k, (s, e, label) in enumerate(intervals, start=1):
            lines += [f"        intervals [{k}]:", f"            xmin = {s:.6f}", f"            xmax = {e:.6f}",
                      f'            text = "{label}"']
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-rttm", type=Path, required=True)
    parser.add_argument("--hyp-rttm", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with wave.open(str(args.wav)) as handle:
        xmax = handle.getnframes() / handle.getframerate()

    ref = read_rttm(args.ref_rttm)
    ref_in = merge(next((v for k, v in ref.items() if k.lower().endswith("inline")), []))
    ref_out = merge(next((v for k, v in ref.items() if k.lower().endswith("outline")), []))
    hyp = {label: merge(segments) for label, segments in read_rttm(args.hyp_rttm).items()}
    labels = sorted(hyp)

    options = labels + [None]
    best, mapping = -1.0, (None, None)
    for a, b in itertools.product(options, options):
        if a is not None and a == b:
            continue
        score = (overlap(ref_in, hyp[a]) if a else 0.0) + (overlap(ref_out, hyp[b]) if b else 0.0)
        if score > best:
            best, mapping = score, (a, b)

    tiers = [
        interval_tier("Reference speaker 1", ref_in, "speech", xmax),
        interval_tier("Reference speaker 2", ref_out, "speech", xmax),
        interval_tier("Fine-tune speaker 1", hyp[mapping[0]] if mapping[0] else [], mapping[0] or "", xmax),
        interval_tier("Fine-tune speaker 2", hyp[mapping[1]] if mapping[1] else [], mapping[1] or "", xmax),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(format_tiers(tiers, xmax))

    print(f"Domain 0 - {xmax:.2f} s; hypothesis speakers: {labels}; mapping: speaker 1 -> {mapping[0]}, speaker 2 -> {mapping[1]}")
    unmapped = [l for l in labels if l not in mapping]
    if unmapped:
        print(f"Not written (unmapped hypothesis speakers): {unmapped}, "
              + ", ".join(f"{l}: {sum(e - s for s, e in hyp[l]):.1f} s" for l in unmapped))
    for name, intervals in tiers:
        speech = [(s, e) for s, e, text in intervals if text]
        print(f"  {name:<22}{len(speech):>4} speech intervals, {sum(e - s for s, e in speech):7.1f} s")


if __name__ == "__main__":
    main()
