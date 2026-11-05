#!/usr/bin/env python3
"""Count transcript segments with embedded <no-speech> tags, per corpus (pure Python).

A segment runs from one [time] mark to the next on the same channel. "Lexical" means it has words after
removing <tags> and (()). "Embedded" means a lexical segment that also contains <no-speech>.
Prefers transcript_roman over transcription per file, as the RTTM builder does.
"""

import argparse
import re
from pathlib import Path

MARK = re.compile(r"\[(\d+(?:\.\d+)?)\]")


def parse(path):
    marks = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = MARK.fullmatch(line.strip())
        if m:
            marks.append([float(m.group(1)), ""])
        elif marks and line.strip():
            marks[-1][1] = (marks[-1][1] + " " + line.strip()).strip()
    return [(t, marks[i + 1][0] if i + 1 < len(marks) else None, x) for i, (t, x) in enumerate(marks)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--splits", default="dev,training")
    parser.add_argument("--branches", default="conversational,scripted")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    splits = args.splits.split(",")
    branches = args.branches.split(",")

    rows = []
    for corpus_dir in sorted(p for p in args.babel_root.iterdir() if p.is_dir()):
        stats = {split: dict(files=0, segs=0, lex=0, emb=0, tags=0, lex_s=0.0, emb_s=0.0, pure_s=0.0) for split in splits}
        for branch in branches:
            for split in splits:
                base = corpus_dir / branch / split
                files = {}
                for kind in ("transcription", "transcript_roman"):  # roman overrides
                    for path in (base / kind).glob("*.txt") if (base / kind).is_dir() else []:
                        files[path.name] = path
                for path in files.values():
                    st = stats[split]
                    st["files"] += 1
                    for start, end, text in parse(path):
                        st["segs"] += 1
                        words = re.sub(r"<[^>]*>|\(\(\)\)", " ", text)
                        lexical = re.search(r"\w", words) is not None
                        embedded = lexical and "<no-speech>" in text
                        duration = (end - start) if end is not None else 0.0
                        if lexical:
                            st["lex"] += 1
                            st["lex_s"] += duration
                        if embedded:
                            st["emb"] += 1
                            st["emb_s"] += duration
                            st["tags"] += text.count("<no-speech>")
                        elif "<no-speech>" in text and not lexical:
                            st["pure_s"] += duration
        rows.append((corpus_dir.name, stats))

    lines = [f"{'corpus':<22}{'split':<10}{'files':>6}{'lex segs':>9}{'embedded %':>11}{'tags/emb seg':>13}{'emb time % of lex time':>24}{'pure-silence s':>16}"]
    summary = []
    for name, stats in rows:
        for split in splits:
            st = stats[split]
            if st["files"] == 0:
                continue
            lines.append(f"{name:<22}{split:<10}{st['files']:>6}{st['lex']:>9}{100 * st['emb'] / max(1, st['lex']):>11.1f}"
                         f"{st['tags'] / max(1, st['emb']):>13.2f}{100 * st['emb_s'] / max(1e-9, st['lex_s']):>24.1f}{st['pure_s']:>16.0f}")
        merged = {k: sum(stats[s][k] for s in splits) for k in stats[splits[0]]}
        summary.append((100 * merged["emb"] / max(1, merged["lex"]), 100 * merged["emb_s"] / max(1e-9, merged["lex_s"]), name, merged))
    lines.append("")
    lines.append("All splits combined, sorted by embedded % of text segments (highest first):")
    lines.append(f"{'corpus':<22}{'files':>6}{'lex segs':>9}{'embedded %':>11}{'emb time % of lex time':>24}")
    for pct, time_pct, name, m in sorted(summary, reverse=True):
        lines.append(f"{name:<22}{m['files']:>6}{m['lex']:>9}{pct:>11.1f}{time_pct:>24.1f}")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
