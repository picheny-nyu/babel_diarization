#!/usr/bin/env python3
"""Stock-embedding similarity between the two speakers of each dev recording.

Per speaker: clean reference speech (VAD-derived reference, other speaker silent with a margin) from that
speaker's own channel, cut into 10 s windows, embedded with the community-1 pipeline's embedding model,
averaged. Reports between-speaker cosine similarity and each speaker's split-half (even vs odd windows)
cosine similarity as a noise reference.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from analyze_confusion import FPS, read_segments
from plot_babel_fbank_tsne import load_channel
from run_babel_inference_and_finetune import load_pipeline
from visualize_babel_diarization import find_audio_pair

RATE = 16000
WINDOW = 10 * RATE
MAX_WINDOWS = 6
MARGIN_FRAMES = int(0.25 * FPS)


def find_embedding(pipeline):
    for name in ("_embedding", "embedding_", "embedding"):
        obj = getattr(pipeline, name, None)
        if obj is not None and callable(obj) and not isinstance(obj, str):
            return obj
    raise RuntimeError("No embedding model found on the pipeline; attributes with 'emb': "
                       f"{[a for a in dir(pipeline) if 'emb' in a.lower()]}")


def frame_mask(segments, frames):
    mask = np.zeros(frames, bool)
    for s, e in segments:
        mask[int(round(s * FPS)):int(round(e * FPS))] = True
    return mask


def dilate(mask, margin):
    out = mask.copy()
    idx = np.where(mask)[0]
    for shift in range(1, margin + 1):
        out[np.clip(idx - shift, 0, len(mask) - 1)] = True
        out[np.clip(idx + shift, 0, len(mask) - 1)] = True
    return out


def clean_windows(wave, own_mask, other_mask):
    frames = len(wave) // (RATE // FPS)
    clean = own_mask[:frames] & ~dilate(other_mask[:frames], MARGIN_FRAMES)
    samples = np.repeat(clean, RATE // FPS)
    speech = wave[:len(samples)][samples[:len(wave)]]
    count = len(speech) // WINDOW
    if count < 2:
        return None, len(speech) / RATE
    picks = np.unique(np.linspace(0, count - 1, min(count, MAX_WINDOWS)).round().astype(int))
    return np.stack([speech[i * WINDOW:(i + 1) * WINDOW] for i in picks]), len(speech) / RATE


def embed(model, windows):
    out = np.asarray(model(torch.from_numpy(windows[:, None, :]).float()))
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def cosine(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return float(a @ b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--corpora", default="", help="comma-separated corpus names; default all")
    parser.add_argument("--max-recordings", type=int, default=0)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from pyannote.audio import Pipeline
    pipeline = load_pipeline(Pipeline, "pyannote/speaker-diarization-community-1", None)
    model = find_embedding(pipeline)
    try:
        model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    except Exception as error:
        print(f"[note] could not move embedding model to device: {error}")

    wanted = [c for c in args.corpora.split(",") if c]
    ft_dirs = {}
    for path in sorted(args.project_dir.glob("*_vadref_baseline_dev_hyp_rttm")):
        corpus = path.name.replace("_vadref_baseline_dev_hyp_rttm", "")
        full = "IARPA_BABEL_BP_101" if corpus == "bp101" else corpus
        if wanted and full not in wanted:
            continue
        ft_dirs[full] = args.project_dir / (f"{corpus}_vadref_finetune_100pct_bs16_dev_hyp_rttm" if corpus == "bp101"
                                            else f"{corpus}_vadref_perlang_finetuned_dev_hyp_rttm")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    done = 0
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["corpus", "record", "clean_s_in", "clean_s_out", "windows_in", "windows_out",
                         "sim_between", "sim_within_in", "sim_within_out"])
        for corpus, directory in ft_dirs.items():
            refs = sorted(directory.glob("*.ref.rttm"))
            if args.max_recordings:
                refs = refs[:args.max_recordings]
            for ref_path in refs:
                record = ref_path.name[:-len(".ref.rttm")]
                try:
                    _, in_path, out_path = find_audio_pair(args.babel_root, corpus, args.split, record)
                    turns = read_segments(ref_path)
                    segs = {c: [(s, e) for s, e, spk in turns if spk.lower().endswith(c.lower())] for c in ("inLine", "outLine")}
                    frames = int(max(e for _, e, _ in turns) * FPS) + 2
                    masks = {c: frame_mask(v, frames) for c, v in segs.items()}
                    result = {}
                    for channel, path, other in (("inLine", in_path, "outLine"), ("outLine", out_path, "inLine")):
                        wave = load_channel(path, RATE)[0][0].numpy()
                        windows, clean_s = clean_windows(wave, masks[channel], masks[other])
                        result[channel] = (None if windows is None else embed(model, windows), clean_s)
                except Exception as error:
                    print(f"[skip] {corpus}/{record}: {error}", flush=True)
                    continue
                row = [corpus, record, f"{result['inLine'][1]:.1f}", f"{result['outLine'][1]:.1f}",
                       0 if result["inLine"][0] is None else len(result["inLine"][0]),
                       0 if result["outLine"][0] is None else len(result["outLine"][0])]
                e_in, e_out = result["inLine"][0], result["outLine"][0]
                between = within_in = within_out = ""
                if e_in is not None and e_out is not None:
                    between = f"{cosine(e_in.mean(0), e_out.mean(0)):.4f}"
                for tag, e in (("in", e_in), ("out", e_out)):
                    if e is not None and len(e) >= 4:
                        value = f"{cosine(e[0::2].mean(0), e[1::2].mean(0)):.4f}"
                        within_in, within_out = (value, within_out) if tag == "in" else (within_in, value)
                writer.writerow(row + [between, within_in, within_out])
                handle.flush()
                done += 1
                if done % 10 == 0:
                    print(f"[progress] {done} recordings, {time.time() - start_time:.0f} s elapsed", flush=True)
    print(f"Done: {done} recordings in {time.time() - start_time:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
