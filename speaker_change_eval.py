#!/usr/bin/env python3
"""Compare speaker-change events in hypothesis RTTMs against a reference RTTM directory."""

import argparse
from pathlib import Path


def read_segments(path: Path):
    segments = []
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            start = float(fields[3])
            segments.append((start, start + float(fields[4]), fields[7]))
    return sorted(segments)


def change_events(segments):
    """Times at which the active speaker label differs from the previous segment's label."""
    events = []
    last = None
    for start, _, label in segments:
        if last is not None and label != last:
            events.append(start)
        last = label
    return events


def match_count(ref_events, hyp_events, tolerance):
    """Greedy one-to-one matching of events within the tolerance."""
    unused = sorted(hyp_events)
    matched = 0
    for event in sorted(ref_events):
        best = min(range(len(unused)), key=lambda i: abs(unused[i] - event), default=None)
        if best is not None and abs(unused[best] - event) <= tolerance:
            matched += 1
            unused.pop(best)
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", type=Path, required=True, help="Directory of <record>.rttm references.")
    parser.add_argument("--hyp-dirs", type=Path, nargs="+", required=True, help="Directories of <record>.hyp.rttm files.")
    parser.add_argument("--tolerance", type=float, nargs="+", default=[0.5, 1.0])
    args = parser.parse_args()

    print(f"{'hypothesis dir':<48} {'tol':>4} {'ref chg':>8} {'hyp chg':>8} {'recall':>7} {'prec':>7}")
    for hyp_dir in args.hyp_dirs:
        records = sorted(p.name[: -len(".hyp.rttm")] for p in hyp_dir.glob("*.hyp.rttm"))
        per_record = []
        for record in records:
            ref_path = args.ref_dir / f"{record}.rttm"
            if not ref_path.is_file():
                continue
            ref = change_events(read_segments(ref_path))
            hyp = change_events(read_segments(hyp_dir / f"{record}.hyp.rttm"))
            per_record.append((ref, hyp))
        for tolerance in args.tolerance:
            n_ref = sum(len(r) for r, _ in per_record)
            n_hyp = sum(len(h) for _, h in per_record)
            matched = sum(match_count(r, h, tolerance) for r, h in per_record)
            recall = matched / n_ref if n_ref else 0.0
            precision = matched / n_hyp if n_hyp else 0.0
            print(f"{hyp_dir.name:<48} {tolerance:>4.1f} {n_ref:>8} {n_hyp:>8} {recall:>7.3f} {precision:>7.3f}")


if __name__ == "__main__":
    main()
