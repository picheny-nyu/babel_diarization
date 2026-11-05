#!/usr/bin/env python3
"""Speaker-confusion analysis for baseline and fine-tuned runs against VAD-derived references.

Confusion follows the pyannote DER definition at collar 0: per 10 ms frame, min(N_ref, N_hyp) minus the number
of reference speakers whose optimally mapped hypothesis speaker is also active.
"""

import argparse
import csv
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FPS = 100
CHANNELS = ("inLine", "outLine")
BUCKETS = [("<1 s", 0.0, 1.0), ("1-5 s", 1.0, 5.0), (">5 s", 5.0, 1e9)]


def read_segments(path):
    segments = []
    for line in Path(path).read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            start = float(fields[3])
            segments.append((start, start + float(fields[4]), fields[7]))
    return segments


def activity(segments, labels, frames):
    act = np.zeros((len(labels), frames), bool)
    for s, e, label in segments:
        act[labels.index(label), int(round(s * FPS)):int(round(e * FPS))] = True
    return act


def best_mapping(overlap):
    options = list(range(overlap.shape[1])) + [None]
    best, mapping = -1, (None, None)
    for a in options:
        for b in options:
            if a is not None and a == b:
                continue
            score = (overlap[0, a] if a is not None else 0) + (overlap[1, b] if b is not None else 0)
            if score > best:
                best, mapping = score, (a, b)
    return mapping


def analyse_recording(ref_path, hyp_path):
    ref_segments, hyp_segments = read_segments(ref_path), read_segments(hyp_path)
    ref_labels = [next((l for _, _, l in ref_segments if l.lower().endswith(c.lower())), None) for c in CHANNELS]
    hyp_labels = sorted({l for _, _, l in hyp_segments}) or ["none"]
    frames = int(max(max(e for _, e, _ in ref_segments), max((e for _, e, _ in hyp_segments), default=0)) * FPS) + 2
    R = np.zeros((2, frames), bool)
    for i, label in enumerate(ref_labels):
        if label is not None:
            R[i] = activity([s for s in ref_segments if s[2] == label], [label], frames)[0]
    H = activity(hyp_segments, hyp_labels, frames) if hyp_segments else np.zeros((1, frames), bool)

    overlap = np.array([[(R[i] & H[j]).sum() for j in range(H.shape[0])] for i in range(2)])
    mapping = best_mapping(overlap)
    nref, nhyp = R.sum(0), H.sum(0)
    correct = np.zeros(frames, int)
    for i, m in enumerate(mapping):
        if m is not None:
            correct += R[i] & H[m]
    conf = np.minimum(nref, nhyp) - correct

    single = nref == 1
    result = {
        "ref_s": R.sum() / FPS,
        "conf_s": conf.sum() / FPS,
        "ref_overlap_s": (nref == 2).sum() / FPS,
        "conf_single_s": conf[single].sum() / FPS,
        "conf_overlap_s": conf[nref == 2].sum() / FPS,
        "conf_ref_in_s": conf[single & R[0]].sum() / FPS,
        "conf_ref_out_s": conf[single & R[1]].sum() / FPS,
        "ref_in_s": R[0].sum() / FPS,
        "ref_out_s": R[1].sum() / FPS,
        "hyp_speakers": int(sum(H[j].sum() >= 0.05 * H.sum() for j in range(H.shape[0]))) if H.sum() else 0,
    }
    for i, name in enumerate(CHANNELS):
        m = mapping[i]
        result[f"recall_{name}"] = float(overlap[i, m] / R[i].sum()) if m is not None and R[i].sum() else 0.0

    flagged = conf > 0
    edges = np.diff(np.concatenate([[0], flagged.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    for name, low, high in BUCKETS:
        result[f"conf_run_{name}"] = float(sum(conf[s:e].sum() for s, e in zip(starts, ends) if low <= (e - s) / FPS < high) / FPS)
    return result


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpora = sorted(p.name.replace("_vadref_baseline_dev_hyp_rttm", "")
                     for p in args.project_dir.glob("*_vadref_baseline_dev_hyp_rttm"))
    rows = []
    for corpus in corpora:
        base_dir = args.project_dir / f"{corpus}_vadref_baseline_dev_hyp_rttm"
        ft_dir = args.project_dir / (f"{corpus}_vadref_finetune_100pct_bs16_dev_hyp_rttm" if corpus == "bp101"
                                      else f"{corpus}_vadref_perlang_finetuned_dev_hyp_rttm")
        for ref_path in sorted(ft_dir.glob("*.ref.rttm")):
            stem = ref_path.name[:-len(".ref.rttm")]
            base_hyp, ft_hyp = base_dir / f"{stem}.hyp.rttm", ft_dir / f"{stem}.hyp.rttm"
            if not (base_hyp.is_file() and ft_hyp.is_file()):
                continue
            row = {"corpus": corpus.replace("IARPA_", "").replace("BABEL_", "").replace("bp101", "BP_101"), "record": stem}
            for tag, hyp in (("base", base_hyp), ("ft", ft_hyp)):
                for key, value in analyse_recording(ref_path, hyp).items():
                    row[f"{tag}_{key}"] = value
            rows.append(row)
        print(f"[done] {corpus}: {sum(r['corpus'] == corpus.replace('IARPA_', '').replace('BABEL_', '').replace('bp101', 'BP_101') for r in rows)} recordings", flush=True)

    with open(args.out_dir / "confusion_per_recording.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ft = lambda key: np.array([r[f"ft_{key}"] for r in rows])
    base = lambda key: np.array([r[f"base_{key}"] for r in rows])
    print(f"\n{len(rows)} recordings, {len(set(r['corpus'] for r in rows))} corpora")
    print(f"Total reference speech {ft('ref_s').sum():.0f} s; confusion baseline {base('conf_s').sum():.0f} s "
          f"({100 * base('conf_s').sum() / base('ref_s').sum():.2f}%), fine-tuned {ft('conf_s').sum():.0f} s "
          f"({100 * ft('conf_s').sum() / ft('ref_s').sum():.2f}%)")

    for tag, get in (("baseline", base), ("fine-tuned", ft)):
        conf = get("conf_s")
        total = conf.sum()
        order = np.sort(conf)[::-1]
        n = len(order)
        print(f"\n--- {tag} ---")
        print(f"Share of confusion from top 10% / 20% of recordings: "
              f"{100 * order[:max(1, n // 10)].sum() / total:.1f}% / {100 * order[:max(1, n // 5)].sum() / total:.1f}%")
        print(f"Confusion in single-speaker ref frames {100 * get('conf_single_s').sum() / total:.1f}%, in reference overlap "
              f"{100 * get('conf_overlap_s').sum() / total:.1f}%")
        print(f"Confusion rate on reference overlap time: {100 * get('conf_overlap_s').sum() / max(1, get('ref_overlap_s').sum() * 2):.1f}% "
              f"of overlap-frame speaker slots; reference overlap = {100 * get('ref_overlap_s').sum() / get('ref_s').sum():.1f}% of ref speech")
        in_conf, out_conf = get("conf_ref_in_s").sum(), get("conf_ref_out_s").sum()
        print(f"Single-speaker confusion by ref channel: inLine {in_conf:.0f} s ({100 * in_conf / get('ref_in_s').sum():.1f}% of inLine speech), "
              f"outLine {out_conf:.0f} s ({100 * out_conf / get('ref_out_s').sum():.1f}% of outLine speech)")
        print("Confusion by length of confused run: " + ", ".join(
            f"{name} {100 * get(f'conf_run_{name}').sum() / total:.1f}%" for name, _, _ in BUCKETS))
        weak = np.minimum(get("recall_inLine"), get("recall_outLine")) < 0.5
        print(f"Recordings where one speaker's best-matched recall < 0.5 (collapse-like): {weak.sum()} of {n}, "
              f"holding {100 * conf[weak].sum() / total:.1f}% of confusion")
        pct = 100 * conf / get("ref_s")
        overlap_pct = 100 * get("ref_overlap_s") / get("ref_s")
        print(f"Spearman, per-recording confusion % vs reference overlap %: {spearman(pct, overlap_pct):.2f}")
        print(f"Hypothesis speakers (>=5% of hyp speech): " + ", ".join(
            f"{k}: {int((get('hyp_speakers') == k).sum())}" for k in sorted(set(get('hyp_speakers').astype(int)))))

    delta = ft("conf_s") - base("conf_s")
    print(f"\nFine-tuning changed confusion: worse in {(delta > 0).sum()} of {len(rows)} recordings, better in {(delta < 0).sum()}")
    print("\nWorst 10 recordings after fine-tuning (confusion % of ref speech):")
    for idx in np.argsort(-(ft("conf_s") / ft("ref_s")))[:10]:
        r = rows[idx]
        print(f"  {r['corpus']:<10}{r['record']:<42} ft {100 * ft('conf_s')[idx] / ft('ref_s')[idx]:5.1f}%  base {100 * base('conf_s')[idx] / base('ref_s')[idx]:5.1f}%  "
              f"ref overlap {100 * ft('ref_overlap_s')[idx] / ft('ref_s')[idx]:4.1f}%  recall in/out {ft('recall_inLine')[idx]:.2f}/{ft('recall_outLine')[idx]:.2f}")

    print(f"\n{'corpus':<11}{'recs':>5}{'base conf%':>11}{'ft conf%':>9}{'top-10% share':>14}{'ref overlap%':>13}")
    for corpus in sorted(set(r["corpus"] for r in rows)):
        idx = [i for i, r in enumerate(rows) if r["corpus"] == corpus]
        conf_ft = ft("conf_s")[idx]
        top = np.sort(conf_ft)[::-1][:max(1, len(idx) // 10)].sum() / max(1e-9, conf_ft.sum())
        print(f"{corpus:<11}{len(idx):>5}{100 * base('conf_s')[idx].sum() / base('ref_s')[idx].sum():>11.2f}"
              f"{100 * conf_ft.sum() / ft('ref_s')[idx].sum():>9.2f}{100 * top:>13.1f}%{100 * ft('ref_overlap_s')[idx].sum() / ft('ref_s')[idx].sum():>12.1f}%")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    pct_ft = 100 * ft("conf_s") / ft("ref_s")
    axes[0, 0].hist([100 * base("conf_s") / base("ref_s"), pct_ft], bins=30, label=["baseline", "fine-tuned"], color=["#999999", "#3569a8"])
    axes[0, 0].set_xlabel("Confusion (% of reference speech) per recording")
    axes[0, 0].set_ylabel("Recordings")
    axes[0, 0].legend()
    axes[0, 0].set_title("Distribution of per-recording confusion", loc="left")
    overlap_pct = 100 * ft("ref_overlap_s") / ft("ref_s")
    axes[0, 1].scatter(overlap_pct, pct_ft, s=8, alpha=0.5, color="#3569a8")
    axes[0, 1].set_xlabel("Reference overlap (both channels active, % of ref speech)")
    axes[0, 1].set_ylabel("Fine-tuned confusion (%)")
    axes[0, 1].set_title(f"Confusion vs reference overlap (Spearman {spearman(pct_ft, overlap_pct):.2f})", loc="left")
    for tag, get, color in (("baseline", base, "#999999"), ("fine-tuned", ft, "#3569a8")):
        order = np.sort(get("conf_s"))[::-1]
        axes[1, 0].plot(100 * np.arange(1, len(order) + 1) / len(order), 100 * np.cumsum(order) / order.sum(), color=color, label=tag)
    axes[1, 0].plot([0, 100], [0, 100], ":", color="gray")
    axes[1, 0].set_xlabel("Recordings, worst first (%)")
    axes[1, 0].set_ylabel("Cumulative share of confusion (%)")
    axes[1, 0].legend()
    axes[1, 0].set_title("Concentration of confusion", loc="left")
    width = 0.35
    for k, (tag, get, color) in enumerate((("baseline", base, "#999999"), ("fine-tuned", ft, "#3569a8"))):
        shares = [100 * get(f"conf_run_{name}").sum() / get("conf_s").sum() for name, _, _ in BUCKETS]
        axes[1, 1].bar(np.arange(len(BUCKETS)) + (k - 0.5) * width, shares, width, color=color, label=tag)
    axes[1, 1].set_xticks(range(len(BUCKETS)))
    axes[1, 1].set_xticklabels([b[0] for b in BUCKETS])
    axes[1, 1].set_xlabel("Length of confused run")
    axes[1, 1].set_ylabel("Share of confusion (%)")
    axes[1, 1].legend()
    axes[1, 1].set_title("Confusion by run length", loc="left")
    fig.savefig(args.out_dir / "confusion_analysis.png", dpi=140)
    print(f"\nSaved figure and per-recording CSV to {args.out_dir}")


if __name__ == "__main__":
    main()
