#!/usr/bin/env python3
"""Speaker confusion by segment context, for baseline and fine-tuned runs against VAD-derived references.

A segment is a contiguous run of reference speech on one channel. Its context is (before, after), where
"speech" means the other channel has reference speech within --delta seconds before the segment start /
after its end (S_S, S_N, N_S, N_N). Confusion is the pyannote DER definition at collar 0, per 10 ms frame;
each confused frame is attributed to the segment(s) covering it (split equally in reference overlap).
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_confusion import CHANNELS, FPS, activity, best_mapping, read_segments

CONTEXTS = ["S_S", "S_N", "N_S", "N_N"]  # (before, after)
MODELS = ["baseline", "fine-tuned"]


def run_bounds(mask):
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.where(edges == 1)[0], np.where(edges == -1)[0]


def confusion_frames(R, hyp_segments, frames):
    hyp_labels = sorted({l for _, _, l in hyp_segments}) or ["none"]
    H = activity(hyp_segments, hyp_labels, frames) if hyp_segments else np.zeros((1, frames), bool)
    overlap = np.array([[(R[i] & H[j]).sum() for j in range(H.shape[0])] for i in range(2)])
    mapping = best_mapping(overlap)
    correct = np.zeros(frames, int)
    for i, m in enumerate(mapping):
        if m is not None:
            correct += R[i] & H[m]
    return np.minimum(R.sum(0), H.sum(0)) - correct


def segment_contexts(R, delta_frames):
    """Per channel: segment id per frame, number of segments, context index per segment, durations."""
    result = []
    frames = R.shape[1]
    for i in range(2):
        starts, ends = run_bounds(R[i])
        other = R[1 - i]
        seg_id = np.full(frames, -1, int)
        contexts = np.empty(len(starts), int)
        for k, (a, b) in enumerate(zip(starts, ends)):
            seg_id[a:b] = k
            before = other[max(0, a - delta_frames):a + 1].any()
            after = other[b - 1:b + delta_frames].any()
            contexts[k] = (0 if before else 2) + (0 if after else 1)
        result.append((seg_id, contexts, (ends - starts) / FPS))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--delta", type=float, default=0.25)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    delta_frames = int(round(args.delta * FPS))

    corpora = sorted(p.name.replace("_vadref_baseline_dev_hyp_rttm", "")
                     for p in args.project_dir.glob("*_vadref_baseline_dev_hyp_rttm"))
    short = lambda c: c.replace("IARPA_", "").replace("BABEL_", "").replace("bp101", "BP_101")
    acc = {}   # (corpus, model) -> [conf_s, ref_s, n_segments] x 4 contexts
    recordings = 0
    for corpus in corpora:
        base_dir = args.project_dir / f"{corpus}_vadref_baseline_dev_hyp_rttm"
        ft_dir = args.project_dir / (f"{corpus}_vadref_finetune_100pct_bs16_dev_hyp_rttm" if corpus == "bp101"
                                      else f"{corpus}_vadref_perlang_finetuned_dev_hyp_rttm")
        for model in MODELS:
            acc[(short(corpus), model)] = np.zeros((3, 4))
        for ref_path in sorted(ft_dir.glob("*.ref.rttm")):
            stem = ref_path.name[:-len(".ref.rttm")]
            hyps = {"baseline": base_dir / f"{stem}.hyp.rttm", "fine-tuned": ft_dir / f"{stem}.hyp.rttm"}
            if not all(p.is_file() for p in hyps.values()):
                continue
            ref_segments = read_segments(ref_path)
            hyp_segments = {m: read_segments(p) for m, p in hyps.items()}
            ends = [e for _, e, _ in ref_segments] + [e for segs in hyp_segments.values() for _, e, _ in segs]
            frames = int(max(ends) * FPS) + 2
            ref_labels = [next((l for _, _, l in ref_segments if l.lower().endswith(c.lower())), None) for c in CHANNELS]
            R = np.zeros((2, frames), bool)
            for i, label in enumerate(ref_labels):
                if label is not None:
                    R[i] = activity([s for s in ref_segments if s[2] == label], [label], frames)[0]
            contexts = segment_contexts(R, delta_frames)
            nref = R.sum(0)
            for model in MODELS:
                conf = confusion_frames(R, hyp_segments[model], frames)
                weight = np.where(nref > 0, conf / np.maximum(nref, 1), 0.0)
                slot = acc[(short(corpus), model)]
                attributed = 0.0
                for i in range(2):
                    seg_id, ctx, durations = contexts[i]
                    if len(ctx) == 0:
                        continue
                    seg_conf = np.bincount(seg_id[R[i]], weights=weight[R[i]], minlength=len(ctx)) / FPS
                    attributed += seg_conf.sum()
                    for c in range(4):
                        sel = ctx == c
                        slot[0, c] += seg_conf[sel].sum()
                        slot[1, c] += durations[sel].sum()
                        slot[2, c] += sel.sum()
                assert abs(attributed - conf.sum() / FPS) < 1e-6, (stem, attributed, conf.sum() / FPS)
            recordings += 1
        print(f"[done] {short(corpus)}", flush=True)

    names = sorted({k[0] for k in acc})
    total = {m: sum(acc[(n, m)] for n in names) for m in MODELS}
    print(f"\n{recordings} recordings, {len(names)} corpora, context window delta = {args.delta} s")
    print("Context = (before, after): S = other speaker's reference speech within delta, N = none")
    for model in MODELS:
        conf, ref, nseg = total[model]
        print(f"\n--- {model}: all corpora (total confusion {conf.sum():.0f} s = {100 * conf.sum() / ref.sum():.2f}% of reference speech) ---")
        print(f"{'context':<8}{'segments %':>11}{'ref speech %':>13}{'mean seg s':>11}{'conf s':>9}{'conf rate %':>12}{'share of conf %':>16}")
        for c, name in enumerate(CONTEXTS):
            print(f"{name:<8}{100 * nseg[c] / nseg.sum():>11.1f}{100 * ref[c] / ref.sum():>13.1f}{ref[c] / max(1, nseg[c]):>11.2f}"
                  f"{conf[c]:>9.0f}{100 * conf[c] / max(1e-9, ref[c]):>12.2f}{100 * conf[c] / conf.sum():>16.1f}")

    def rates(model):
        return np.array([[100 * acc[(n, model)][0, c] / max(1e-9, acc[(n, model)][1, c]) for c in range(4)] for n in names])

    def shares(model):
        return np.array([[100 * acc[(n, model)][0, c] / max(1e-9, acc[(n, model)][0].sum()) for c in range(4)] for n in names])

    ft_rate, base_rate, ft_share, base_share = rates("fine-tuned"), rates("baseline"), shares("fine-tuned"), shares("baseline")
    print("\n--- per language: confusion rate % by context (before_after) ---")
    head = "".join(f"{c:>7}" for c in CONTEXTS)
    print(f"{'corpus':<11}| fine-tuned rate{'':>{max(0, len(head) - 15)}}| baseline rate{'':>{max(0, len(head) - 13)}}| fine-tuned share of confusion %")
    print(f"{'':<11}|{head} |{head} |{head}")
    for k, n in enumerate(names):
        print(f"{n:<11}|" + "".join(f"{v:>7.2f}" for v in ft_rate[k]) + " |" + "".join(f"{v:>7.2f}" for v in base_rate[k])
              + " |" + "".join(f"{v:>7.1f}" for v in ft_share[k]))
    print("\nAcross corpora, fine-tuned confusion rate % by context: min / median / max")
    for c, name in enumerate(CONTEXTS):
        print(f"  {name}: {ft_rate[:, c].min():.2f} / {np.median(ft_rate[:, c]):.2f} / {ft_rate[:, c].max():.2f}")
    highest = np.argmax(ft_rate, axis=1)
    print("Highest-rate context per corpus (fine-tuned): " + ", ".join(f"{name} in {int((highest == c).sum())}" for c, name in enumerate(CONTEXTS)))
    change = ft_rate - base_rate
    print("Mean change in rate after fine-tuning (percentage points): " + ", ".join(f"{name} {change[:, c].mean():+.2f}" for c, name in enumerate(CONTEXTS)))
    print("Corpora where fine-tuning reduced the rate, by context: " + ", ".join(f"{name} {int((change[:, c] < 0).sum())}/{len(names)}" for c, name in enumerate(CONTEXTS)))

    with open(args.out_dir / "context_confusion.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["corpus", "model", "context", "n_segments", "ref_s", "conf_s"])
        for (name, model), values in sorted(acc.items()):
            for c, context in enumerate(CONTEXTS):
                writer.writerow([name, model, context, int(values[2, c]), f"{values[1, c]:.2f}", f"{values[0, c]:.2f}"])

    fig, axes = plt.subplots(2, 2, figsize=(16, 15), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1, 2.2]})
    x = np.arange(4)
    for k, (model, color) in enumerate(zip(MODELS, ["#999999", "#3569a8"])):
        conf, ref, nseg = total[model]
        axes[0, 0].bar(x + (k - 0.5) * 0.35, 100 * conf / ref, 0.35, color=color, label=model)
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(CONTEXTS)
    axes[0, 0].set_ylabel("Confusion rate (% of reference speech in context)")
    axes[0, 0].set_title(f"Confusion rate by context, all corpora (delta {args.delta} s)", loc="left")
    axes[0, 0].legend()
    conf, ref, nseg = total["fine-tuned"]
    axes[0, 1].bar(x - 0.175, 100 * ref / ref.sum(), 0.35, color="#c4622d", label="share of reference speech")
    axes[0, 1].bar(x + 0.175, 100 * conf / conf.sum(), 0.35, color="#3569a8", label="share of confusion")
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(CONTEXTS)
    axes[0, 1].set_ylabel("%")
    axes[0, 1].set_title("Fine-tuned: where the speech is vs where the confusion is", loc="left")
    axes[0, 1].legend()
    for ax, data, title, cmap in ((axes[1, 0], ft_rate, "Fine-tuned confusion rate (%) by language and context", "viridis"),
                                  (axes[1, 1], change, "Change after fine-tuning (percentage points; negative = better)", "coolwarm")):
        limit = np.abs(data).max() if cmap == "coolwarm" else None
        image = ax.imshow(data, aspect="auto", cmap=cmap, vmin=-limit if limit else None, vmax=limit)
        ax.set_xticks(range(4)); ax.set_xticklabels(CONTEXTS)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        fig.colorbar(image, ax=ax, shrink=0.7)
        for r in range(data.shape[0]):
            for c in range(4):
                ax.text(c, r, f"{data[r, c]:.1f}", ha="center", va="center", fontsize=7, color="white" if cmap == "viridis" else "black")
    fig.savefig(args.out_dir / "context_confusion.png", dpi=130)
    print(f"\nSaved figure and CSV to {args.out_dir}")


if __name__ == "__main__":
    main()
