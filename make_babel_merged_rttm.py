#!/usr/bin/env python3
"""
Build a single two-speaker RTTM file per Babel recording pair.

This matches the data layout you described:
- each recording has two .sph files: *_inLine.sph and *_outLine.sph
- each corresponding transcript file is stored as *_inLine.txt and *_outLine.txt
- transcript_roman is preferred; transcription is used as a fallback
- inLine segments map to speakerA and outLine segments map to speakerB

The output RTTM for each recording contains both speakers and is sorted by segment
start time across speakers.

Usage:
  python make_babel_merged_rttm.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --out-root /projects/rps/map22/pichenylab/squash/babel_mount/babel_rttm \
      --corpora IARPA_BABEL_BP_101 \
      --splits training,dev

Omit --corpora to process every IARPA_* corpus under --babel-root. Omit
--splits to process both training and dev for each corpus (the default).
"""

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple


def sanitize_text(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def transcript_to_segments(txt_path: Path) -> List[Tuple[float, float]]:
    """Convert a Babel timestamped transcript text file to (start, end) segments."""
    lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    segments: List[Tuple[float, float]] = []

    current_start = None
    buffered = []

    def flush(end_time: float):
        nonlocal current_start, buffered
        if current_start is None:
            return

        cleaned = " ".join(
            sanitize_text(line) for line in buffered if sanitize_text(line)
        ).strip()

        if cleaned:
            duration = max(0.0, end_time - current_start)
            if duration > 0.0:
                segments.append((current_start, end_time))

        buffered = []
        current_start = end_time

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        m = re.match(r"^\[(.+?)\]\s*$", line)
        if m:
            t = float(m.group(1))
            if current_start is None:
                current_start = t
            else:
                flush(t)
            continue

        if current_start is not None:
            buffered.append(line)

    return segments


def write_rttm_for_recording(
    record_id: str,
    in_segments: List[Tuple[float, float]],
    out_segments: List[Tuple[float, float]],
    out_rttm: Path,
) -> None:
    """Write one RTTM file with segments sorted by start time across speakers."""
    out_rttm.parent.mkdir(parents=True, exist_ok=True)

    in_speaker = f"{record_id}_inLine"
    out_speaker = f"{record_id}_outLine"

    entries: List[Tuple[float, float, str]] = []
    entries.extend((start, end, in_speaker) for start, end in in_segments)
    entries.extend((start, end, out_speaker) for start, end in out_segments)
    entries.sort(key=lambda x: (x[0], x[1], x[2]))

    with out_rttm.open("w", encoding="utf-8") as f:
        for start, end, speaker in entries:
            duration = max(0.0, end - start)
            if duration <= 0.0:
                continue
            f.write(
                f"SPEAKER {record_id} 1 {start:.3f} {duration:.3f} "
                f"<NA> <NA> {speaker} <NA> <NA>\n"
            )


def get_corpora(babel_root: Path, corpora_arg: str | None) -> List[str]:
    if corpora_arg:
        return [c.strip() for c in corpora_arg.split(",") if c.strip()]
    return sorted(
        p.name for p in babel_root.iterdir() if p.is_dir() and p.name.startswith("IARPA_")
    )


def find_transcript_pair_dirs(corpus_dir: Path, split: str) -> List[Path]:
    candidates: List[Path] = []
    for branch in ["conversational", "scripted"]:
        base = corpus_dir / branch / split
        if not base.exists():
            continue

        # Use the Romanized transcripts when available. Some Babel languages
        # only provide the native transcription directory.
        transcript_roman = base / "transcript_roman"
        transcription = base / "transcription"
        if transcript_roman.exists():
            candidates.append(transcript_roman)
        elif transcription.exists():
            candidates.append(transcription)
    return sorted(set(candidates))


def pair_stems_for_dir(txdir: Path) -> Dict[str, List[Path]]:
    """Map recording base name to the corresponding inLine/outLine transcript files."""
    by_base: Dict[str, List[Path]] = {}
    for p in txdir.rglob("*.txt"):
        name = p.name
        if name.endswith("_inLine.txt") or name.endswith("_outLine.txt"):
            base = name[:-len("_inLine.txt")] if name.endswith("_inLine.txt") else name[:-len("_outLine.txt")]
            by_base.setdefault(base, []).append(p)
    return by_base


def process_corpus(corpus_name: str, babel_root: Path, out_root: Path, split: str) -> None:
    corpus_dir = babel_root / corpus_name
    transcript_dirs = find_transcript_pair_dirs(corpus_dir, split)
    if not transcript_dirs:
        print(f"No transcript_roman or transcription dirs found for {corpus_name}/{split}")
        return

    out_dir = out_root / corpus_name / split / "rttm"
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for txdir in transcript_dirs:
        by_base = pair_stems_for_dir(txdir)
        for base, files in sorted(by_base.items()):
            in_files = [p for p in files if p.name.endswith("_inLine.txt")]
            out_files = [p for p in files if p.name.endswith("_outLine.txt")]
            if not in_files or not out_files:
                continue

            # There should be exactly one inLine and one outLine transcript per recording.
            in_file = in_files[0]
            out_file = out_files[0]

            in_segs = transcript_to_segments(in_file)
            out_segs = transcript_to_segments(out_file)

            record_id = base
            rttm_path = out_dir / f"{record_id}.rttm"
            write_rttm_for_recording(record_id, in_segs, out_segs, rttm_path)
            count += 1

    print(f"[OK] {corpus_name}/{split}: wrote {count} two-speaker RTTM files to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Create one merged RTTM per Babel recording pair.")
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--corpora",
        type=str,
        default=None,
        help="Comma-separated corpus names. Omit to process every IARPA_* corpus found.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="training,dev",
        help="Comma-separated splits to process for each corpus (default: training,dev).",
    )
    args = parser.parse_args()

    valid_splits = {"dev", "eval", "training", "sub-train"}
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    invalid = [s for s in splits if s not in valid_splits]
    if invalid:
        raise ValueError(f"Invalid split(s) {invalid}; choose from {sorted(valid_splits)}")

    corpora = get_corpora(args.babel_root, args.corpora)
    for corpus in corpora:
        for split in splits:
            process_corpus(corpus, args.babel_root, args.out_root, split)

    print("Done.")
    print(f"Output root: {args.out_root}")


if __name__ == "__main__":
    main()
