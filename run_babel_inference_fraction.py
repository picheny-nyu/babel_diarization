#!/usr/bin/env python3
"""
Run pyannote diarization on merged Babel channel pairs and compute aggregate metrics.

For each recording pair:
- load *_inLine.sph and *_outLine.sph
- downmix each to mono if needed
- merge by simple addition (inLine + outLine)
- run diarization on in-memory waveform
- compare with one RTTM reference file per recording

Expected RTTM path layout:
  <rttm_root>/<corpus>/<split>/rttm/<record_id>.rttm

Usage:
  python run_babel_inference_fraction.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
      --corpora IARPA_BABEL_OP3_401 \
      --split dev \
      --fraction 0.1 \
      --seed 42 \
      --model pyannote/speaker-diarization-community-1
"""

import argparse
import random
import re
import shutil
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

TORCHAUDIO = None


def get_torchaudio():
    global TORCHAUDIO
    if TORCHAUDIO is None:
        import torchaudio as _torchaudio
        TORCHAUDIO = _torchaudio
    return TORCHAUDIO


def import_pyannote_components():
    """Import pyannote components with actionable error messages."""
    try:
        from pyannote.audio import Pipeline
        from pyannote.metrics.diarization import DiarizationErrorRate
        return Pipeline, DiarizationErrorRate
    except Exception as exc:
        msg = str(exc)
        if "torchvision" in msg and "extension" in msg:
            raise RuntimeError(
                "Detected a broken torchvision installation (usually torch/torchvision mismatch).\n"
                "For diarization, fastest fix is:\n"
                "  1) pip uninstall -y torchvision\n"
                "  2) re-run this script\n"
                "If you need torchvision, reinstall a version matching your torch build."
            ) from exc

        raise RuntimeError(
            "Failed to import pyannote stack. Check versions for "
            "torch/torchaudio/pyannote/lightning/torchmetrics."
        ) from exc


def configure_torchaudio_backend() -> None:
    """Best-effort backend configuration across torchaudio versions."""
    torchaudio = get_torchaudio()
    set_backend = getattr(torchaudio, "set_audio_backend", None)
    if callable(set_backend):
        try:
            set_backend("sox_io")
        except Exception:
            # Keep default backend if sox_io is unavailable.
            pass


def load_pipeline(Pipeline, model: str, hf_token: Optional[str]):
    """Load pyannote pipeline across API variants."""
    if hf_token is None:
        return Pipeline.from_pretrained(model)

    try:
        return Pipeline.from_pretrained(model, token=hf_token)
    except TypeError:
        return Pipeline.from_pretrained(model, use_auth_token=hf_token)


def run_pipeline_with_optional_hook(pipeline, file_dict: Dict, use_progress_hook: bool):
    """Run pipeline with optional pyannote progress hook when available."""
    if not use_progress_hook:
        return pipeline(file_dict)

    try:
        from pyannote.audio.pipelines.utils.hook import ProgressHook

        with ProgressHook() as hook:
            return pipeline(file_dict, hook=hook)
    except Exception:
        # Fallback silently if hook API is unavailable in this pyannote version.
        return pipeline(file_dict)


def get_corpora(babel_root: Path, corpora_arg: Optional[str]) -> List[str]:
    if corpora_arg:
        return [c.strip() for c in corpora_arg.split(",") if c.strip()]
    return sorted(
        p.name for p in babel_root.iterdir() if p.is_dir() and p.name.startswith("IARPA_")
    )


def find_audio_pairs(corpus_dir: Path, split: str) -> List[Tuple[str, Path, Path]]:
    """Return list of (record_id, in_path, out_path) from .sph or .wav channel files."""
    pairs: List[Tuple[str, Path, Path]] = []

    for branch in ["conversational", "scripted"]:
        audio_dir = corpus_dir / branch / split / "audio"
        if not audio_dir.exists():
            continue

        in_map: Dict[str, Path] = {}
        out_map: Dict[str, Path] = {}

        channel_suffix = re.compile(r"^(?P<base>.+)_(?P<chan>inline|outline)$", re.IGNORECASE)

        for p in sorted(audio_dir.rglob("*")):
            if not p.is_file():
                continue

            ext = p.suffix.lower()
            if ext not in {".sph", ".wav"}:
                continue

            m = channel_suffix.match(p.stem)
            if m is None:
                continue

            record_id = m.group("base")
            channel = m.group("chan").lower()
            if channel == "inline":
                if record_id not in in_map:
                    in_map[record_id] = p
            elif channel == "outline":
                if record_id not in out_map:
                    out_map[record_id] = p

        for record_id in sorted(set(in_map.keys()) & set(out_map.keys())):
            pairs.append((record_id, in_map[record_id], out_map[record_id]))

    return pairs


def parse_rttm(rttm_path: Path):
    """Parse RTTM into pyannote.core.Annotation and return (annotation, total_speech_seconds)."""
    from pyannote.core import Annotation, Segment

    annotation = Annotation(uri=rttm_path.stem)
    track = 0
    total_speech = 0.0

    with rttm_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0] != "SPEAKER":
                continue

            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            end = start + duration

            annotation[Segment(start, end), track] = speaker
            track += 1
            total_speech += max(0.0, duration)

    return annotation, total_speech


def to_annotation(hypothesis):
    """Coerce pyannote diarization outputs into a pyannote Annotation."""
    if hasattr(hypothesis, "get_timeline"):
        return hypothesis

    for attr in ("annotation", "diarization", "speaker_diarization"):
        if hasattr(hypothesis, attr):
            candidate = getattr(hypothesis, attr)
            if hasattr(candidate, "get_timeline"):
                return candidate

    if isinstance(hypothesis, dict):
        for key in ("annotation", "diarization", "speaker_diarization"):
            candidate = hypothesis.get(key)
            if candidate is not None and hasattr(candidate, "get_timeline"):
                return candidate

    raise TypeError(f"Unsupported diarization output type: {type(hypothesis)!r}")


def load_merge_waveform(
    in_path: Path,
    out_path: Path,
    record_id: str,
    target_sample_rate: int = 8000,
):
    torchaudio = get_torchaudio()
    w_in, sr_in = torchaudio.load(str(in_path))
    w_out, sr_out = torchaudio.load(str(out_path))

    if w_in.shape[0] > 1:
        w_in = w_in.mean(dim=0, keepdim=True)
    if w_out.shape[0] > 1:
        w_out = w_out.mean(dim=0, keepdim=True)

    # Resample each side to the same target rate to avoid skipping mixed-rate pairs
    # (e.g., one side at 48kHz and the other at 8kHz).
    if sr_in != target_sample_rate:
        w_in = torchaudio.functional.resample(w_in, sr_in, target_sample_rate)
        sr_in = target_sample_rate
    if sr_out != target_sample_rate:
        w_out = torchaudio.functional.resample(w_out, sr_out, target_sample_rate)
        sr_out = target_sample_rate

    if w_in.shape[1] != w_out.shape[1]:
        min_len = min(w_in.shape[1], w_out.shape[1])
        w_in = w_in[:, :min_len]
        w_out = w_out[:, :min_len]

    merged = w_in + w_out
    return merged, sr_in


def comp_get(components: Dict, token: str, default: float = 0.0) -> float:
    token = token.lower()
    for k, v in components.items():
        key = str(k).lower().replace("_", " ")
        if token in key:
            return float(v)
    return default


def print_native_metric_report(metric, title: str) -> bool:
    """Print native pyannote metric report; return True on success."""
    try:
        report = metric.report(display=False)
        print(f"\n{title}")
        # Force full report rendering so middle rows are never truncated.
        try:
            import pandas as pd

            with pd.option_context(
                "display.max_rows",
                None,
                "display.max_columns",
                None,
                "display.width",
                10000,
                "display.max_colwidth",
                None,
            ):
                print(report.to_string(max_rows=None, max_cols=None))
        except Exception:
            # Fallback for non-pandas or older signatures.
            try:
                print(report.to_string(max_rows=None))
            except TypeError:
                print(report.to_string())
        return True
    except Exception:
        return False


def parse_keys(keys_arg: Optional[str], keys_file: Optional[Path]) -> List[str]:
    """Parse user-provided recording keys from arg and/or file."""
    keys: List[str] = []

    if keys_arg:
        for item in keys_arg.split(","):
            item = item.strip()
            if item:
                keys.append(item)

    if keys_file is not None:
        text = keys_file.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            keys.append(line)

    # Deduplicate while preserving order.
    dedup: List[str] = []
    seen = set()
    for k in keys:
        if k not in seen:
            seen.add(k)
            dedup.append(k)
    return dedup


def save_annotation_as_rttm(annotation, out_path: Path) -> None:
    """Write pyannote Annotation to RTTM file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for segment, _, label in annotation.itertracks(yield_label=True):
            start = float(segment.start)
            duration = float(segment.end - segment.start)
            if duration <= 0.0:
                continue
            f.write(
                f"SPEAKER {annotation.uri or out_path.stem} 1 {start:.3f} {duration:.3f} "
                f"<NA> <NA> {label} <NA> <NA>\n"
            )


def main() -> None:
    print("[boot] run_babel_inference_fraction.py starting...", flush=True)

    parser = argparse.ArgumentParser(description="Run Babel inference on merged channels and compute DER components.")
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--rttm-root", type=Path, required=True)
    parser.add_argument("--corpora", type=str, default=None)
    parser.add_argument("--split", choices=["dev", "eval", "training", "sub-train"], required=True)
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of available paired recordings to evaluate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keys",
        type=str,
        default=None,
        help="Comma-separated recording keys to evaluate exactly (overrides --fraction).",
    )
    parser.add_argument(
        "--keys-file",
        type=Path,
        default=None,
        help="Path to text file with one recording key per line (overrides --fraction).",
    )
    parser.add_argument("--model", type=str, default="pyannote/speaker-diarization-community-1")
    parser.add_argument(
        "--merge-sample-rate",
        type=int,
        default=16000,
        help="Resample each channel to this rate before merging (default: 8000).",
    )
    parser.add_argument(
        "--run-label",
        type=str,
        default="baseline (stock community-1)",
        help="Label used in per-file summary output.",
    )
    parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face token.")
    parser.add_argument(
        "--save-hyp-rttm-dir",
        type=Path,
        default=None,
        help="Optional output directory where hypothesis RTTMs are written as <record_id>.hyp.rttm",
    )
    parser.add_argument(
        "--save-merged-audio-dir",
        type=Path,
        default=None,
        help="Optional output directory where merged audio is written as <record_id>.wav",
    )
    parser.add_argument(
        "--save-ref-rttm-copy",
        action="store_true",
        help="When saving hypotheses, also copy matched reference RTTM as <record_id>.ref.rttm",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Execution device for pyannote pipeline.",
    )
    parser.add_argument(
        "--max-duration-seconds",
        type=float,
        default=0.0,
        help="If > 0, clip merged audio to this duration for faster smoke tests.",
    )
    parser.add_argument(
        "--no-progress-hook",
        action="store_true",
        help="Disable pyannote ProgressHook display during diarization.",
    )
    parser.add_argument(
        "--quiet-pooling-warning",
        action="store_true",
        help="Suppress known non-fatal pyannote pooling std() warning.",
    )
    args = parser.parse_args()

    if args.fraction <= 0.0 or args.fraction > 1.0:
        raise ValueError("--fraction must be in (0, 1].")

    selected_keys = parse_keys(args.keys, args.keys_file)

    if args.quiet_pooling_warning:
        warnings.filterwarnings(
            "ignore",
            message=r"std\(\): degrees of freedom is <= 0.*",
            category=UserWarning,
        )

    print("[init] importing pyannote components...", flush=True)

    Pipeline, DiarizationErrorRate = import_pyannote_components()
    print("[init] importing torchaudio...", flush=True)
    _ = get_torchaudio()
    configure_torchaudio_backend()
    print(f"[init] loading pipeline: {args.model}", flush=True)
    pipeline = load_pipeline(Pipeline, args.model, args.hf_token)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    if device == "cuda" and not torch.cuda.is_available():
        print("[init] requested cuda but CUDA is unavailable; falling back to cpu", flush=True)
        device = "cpu"

    try:
        pipeline.to(torch.device(device))
    except Exception:
        # Some versions manage device internally; continue if .to is unsupported.
        pass

    print("[init] pipeline loaded.", flush=True)
    print(f"[init] device={device}", flush=True)

    all_items: List[Tuple[str, str, Path, Path, Path]] = []
    # (corpus, record_id, in_path, out_path, rttm_path)

    print("[scan] collecting paired recordings and RTTM matches...", flush=True)
    for corpus in get_corpora(args.babel_root, args.corpora):
        corpus_dir = args.babel_root / corpus
        if not corpus_dir.exists():
            continue

        for record_id, in_path, out_path in find_audio_pairs(corpus_dir, args.split):
            rttm_path = args.rttm_root / corpus / args.split / "rttm" / f"{record_id}.rttm"
            if rttm_path.exists():
                all_items.append((corpus, record_id, in_path, out_path, rttm_path))

    if not all_items:
        raise RuntimeError("No paired recordings with matching RTTM files were found.")

    n_total = len(all_items)

    if selected_keys:
        item_by_key = {record_id: item for item in all_items for _, record_id, _, _, _ in [item]}
        chosen = [item_by_key[k] for k in selected_keys if k in item_by_key]
        missing = [k for k in selected_keys if k not in item_by_key]
        if missing:
            print(f"[scan] warning: {len(missing)} requested keys not found in available set.", flush=True)
            for k in missing:
                print(f"[scan] missing key: {k}", flush=True)
        if not chosen:
            raise RuntimeError("None of the requested keys were found with matching audio+RTTM.")
        n_pick = len(chosen)
        print(f"[scan] found {n_total} paired recordings with RTTM; evaluating {n_pick} requested keys.", flush=True)

    else:
        random.seed(args.seed)
        n_pick = n_total if args.fraction == 1.0 else max(1, int(round(n_total * args.fraction)))
        chosen = all_items if n_pick == n_total else random.sample(all_items, n_pick)
        print(f"[scan] found {n_total} paired recordings with RTTM; evaluating {n_pick} (fraction={args.fraction:.4f}).", flush=True)

    items_by_corpus: Dict[str, List[Tuple[str, str, Path, Path, Path]]] = defaultdict(list)
    for item in chosen:
        items_by_corpus[item[0]].append(item)

    # Combined (all-corpora) accumulators, reported as a final rollup only.
    metric0_all = DiarizationErrorRate(collar=0.0)
    metric025_all = DiarizationErrorRate(collar=0.25)

    agg_all_total = {"c0": 0.0, "c025": 0.0}
    agg_all_confusion = {"c0": 0.0, "c025": 0.0}
    agg_all_missed = {"c0": 0.0, "c025": 0.0}
    agg_all_false_alarm = {"c0": 0.0, "c025": 0.0}
    agg_all_ref_speech = 0.0

    processed = 0
    skipped = 0
    file_counter = 0

    for corpus in sorted(items_by_corpus.keys()):
        corpus_items = items_by_corpus[corpus]

        print(f"\n{'=' * 70}", flush=True)
        print(f"Processing corpus: {corpus}  ({len(corpus_items)} recordings)", flush=True)
        print(f"{'=' * 70}", flush=True)

        metric0_corpus = DiarizationErrorRate(collar=0.0)
        metric025_corpus = DiarizationErrorRate(collar=0.25)

        agg_c0_total = 0.0
        agg_c0_confusion = 0.0
        agg_c0_missed = 0.0
        agg_c0_false_alarm = 0.0

        agg_c025_total = 0.0
        agg_c025_confusion = 0.0
        agg_c025_missed = 0.0
        agg_c025_false_alarm = 0.0

        corpus_ref_speech = 0.0
        corpus_processed = 0

        for _, record_id, in_path, out_path, rttm_path in corpus_items:
            file_counter += 1
            try:
                file_t0 = time.perf_counter()
                print(f"[run ] {corpus}/{record_id} :: parse RTTM", flush=True)
                reference, ref_speech = parse_rttm(rttm_path)

                print(f"[run ] {corpus}/{record_id} :: load+merge audio", flush=True)
                waveform, sample_rate = load_merge_waveform(
                    in_path,
                    out_path,
                    record_id,
                    target_sample_rate=args.merge_sample_rate,
                )

                if args.max_duration_seconds and args.max_duration_seconds > 0.0:
                    max_samples = int(args.max_duration_seconds * sample_rate)
                    if waveform.shape[1] > max_samples:
                        waveform = waveform[:, :max_samples]
                        print(
                            f"[run ] {corpus}/{record_id} :: clipped to {args.max_duration_seconds:.2f}s",
                            flush=True,
                        )

                audio_seconds = waveform.shape[1] / float(sample_rate)
                print(
                    f"[run ] {corpus}/{record_id} :: merged duration={audio_seconds:.2f}s sr={sample_rate}",
                    flush=True,
                )

                if args.save_merged_audio_dir is not None:
                    merged_audio_dir = args.save_merged_audio_dir
                    merged_audio_dir.mkdir(parents=True, exist_ok=True)
                    merged_audio_path = merged_audio_dir / f"{record_id}.wav"
                    torchaudio = get_torchaudio()
                    torchaudio.save(str(merged_audio_path), waveform, sample_rate)
                    print(
                        f"[run ] {corpus}/{record_id} :: saved merged audio to {merged_audio_path}",
                        flush=True,
                    )

                dia_t0 = time.perf_counter()
                print(f"[run ] {corpus}/{record_id} :: diarization started", flush=True)
                hypothesis = run_pipeline_with_optional_hook(
                    pipeline,
                    {
                        "waveform": waveform,
                        "sample_rate": sample_rate,
                        "uri": record_id,
                    },
                    use_progress_hook=(not args.no_progress_hook),
                )
                dia_elapsed = time.perf_counter() - dia_t0
                print(
                    f"[run ] {corpus}/{record_id} :: diarization done in {dia_elapsed:.2f}s",
                    flush=True,
                )

                hypothesis = to_annotation(hypothesis)

                if args.save_hyp_rttm_dir is not None:
                    hyp_dir = args.save_hyp_rttm_dir
                    hyp_path = hyp_dir / f"{record_id}.hyp.rttm"
                    save_annotation_as_rttm(hypothesis, hyp_path)
                    if args.save_ref_rttm_copy:
                        ref_copy_path = hyp_dir / f"{record_id}.ref.rttm"
                        ref_copy_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(rttm_path, ref_copy_path)

                der0_value = float(metric0_corpus(reference, hypothesis, detailed=False))
                der025_value = float(metric025_corpus(reference, hypothesis, detailed=False))
                # Also register with the combined (all-corpora) accumulators for the final rollup.
                metric0_all(reference, hypothesis, detailed=False)
                metric025_all(reference, hypothesis, detailed=False)

                components0 = metric0_corpus.compute_components(reference, hypothesis)
                components025 = metric025_corpus.compute_components(reference, hypothesis)

                total0 = comp_get(components0, "total", 0.0)
                confusion0 = comp_get(components0, "confusion", 0.0)
                missed0 = comp_get(components0, "miss", 0.0)
                false_alarm0 = comp_get(components0, "false", 0.0)

                total025 = comp_get(components025, "total", 0.0)
                confusion025 = comp_get(components025, "confusion", 0.0)
                missed025 = comp_get(components025, "miss", 0.0)
                false_alarm025 = comp_get(components025, "false", 0.0)

                agg_c0_total += total0
                agg_c0_confusion += confusion0
                agg_c0_missed += missed0
                agg_c0_false_alarm += false_alarm0

                agg_c025_total += total025
                agg_c025_confusion += confusion025
                agg_c025_missed += missed025
                agg_c025_false_alarm += false_alarm025

                corpus_ref_speech += ref_speech
                corpus_processed += 1
                processed += 1

                file_elapsed = time.perf_counter() - file_t0

                print(
                    f"[{file_counter:05d}] {corpus} :: {record_id}  (elapsed={file_elapsed:.2f}s)",
                    flush=True,
                )
                print(
                    f"      collar=0.00  DER={der0_value:.3f}  "
                    f"FA={false_alarm0:.3f}  Miss={missed0:.3f}  SpkErr={confusion0:.3f}"
                )
                print(
                    f"      collar=0.25  DER={der025_value:.3f}  "
                    f"FA={false_alarm025:.3f}  Miss={missed025:.3f}  SpkErr={confusion025:.3f}"
                )

            except Exception as exc:
                skipped += 1
                print(f"[skip] {corpus}/{record_id}: {exc}")

        agg_all_total["c0"] += agg_c0_total
        agg_all_confusion["c0"] += agg_c0_confusion
        agg_all_missed["c0"] += agg_c0_missed
        agg_all_false_alarm["c0"] += agg_c0_false_alarm

        agg_all_total["c025"] += agg_c025_total
        agg_all_confusion["c025"] += agg_c025_confusion
        agg_all_missed["c025"] += agg_c025_missed
        agg_all_false_alarm["c025"] += agg_c025_false_alarm

        agg_all_ref_speech += corpus_ref_speech

        print(f"\n----- SUMMARY for corpus: {corpus} -----", flush=True)
        print(f"  files processed: {corpus_processed}")

        if agg_c0_total > 0.0:
            der0 = (agg_c0_confusion + agg_c0_missed + agg_c0_false_alarm) / agg_c0_total
            print(
                f"  collar=0.00  DER={der0:.4f} ({100.0 * der0:.2f}%)  "
                f"FA={agg_c0_false_alarm:.3f}  Miss={agg_c0_missed:.3f}  "
                f"SpkErr={agg_c0_confusion:.3f}  total_ref={agg_c0_total:.3f}s"
            )
        else:
            print("  collar=0.00  no reference speech accumulated")

        if agg_c025_total > 0.0:
            der025 = (agg_c025_confusion + agg_c025_missed + agg_c025_false_alarm) / agg_c025_total
            print(
                f"  collar=0.25  DER={der025:.4f} ({100.0 * der025:.2f}%)  "
                f"FA={agg_c025_false_alarm:.3f}  Miss={agg_c025_missed:.3f}  "
                f"SpkErr={agg_c025_confusion:.3f}  total_ref={agg_c025_total:.3f}s"
            )
        else:
            print("  collar=0.25  no reference speech accumulated")

        print_native_metric_report(metric0_corpus, f"Native pyannote report for {corpus} (collar=0.00)")
        print_native_metric_report(metric025_corpus, f"Native pyannote report for {corpus} (collar=0.25)")

    if processed == 0:
        raise RuntimeError("All selected recordings failed during inference/evaluation.")

    print(f"\n{'=' * 70}")
    print("Combined summary across all processed corpora")
    print(f"{'=' * 70}")

    print_native_metric_report(metric0_all, "Native pyannote report, combined (collar=0.00)")
    print_native_metric_report(metric025_all, "Native pyannote report, combined (collar=0.25)")

    if agg_all_total["c0"] > 0.0:
        der0 = (agg_all_confusion["c0"] + agg_all_missed["c0"] + agg_all_false_alarm["c0"]) / agg_all_total["c0"]
        print(
            f"  collar=0.00  DER={der0:.4f} ({100.0 * der0:.2f}%)  "
            f"FA={agg_all_false_alarm['c0']:.3f}  Miss={agg_all_missed['c0']:.3f}  "
            f"SpkErr={agg_all_confusion['c0']:.3f}  total_ref={agg_all_total['c0']:.3f}s"
        )
    else:
        print("  collar=0.00  no reference speech accumulated")

    if agg_all_total["c025"] > 0.0:
        der025 = (agg_all_confusion["c025"] + agg_all_missed["c025"] + agg_all_false_alarm["c025"]) / agg_all_total["c025"]
        print(
            f"  collar=0.25  DER={der025:.4f} ({100.0 * der025:.2f}%)  "
            f"FA={agg_all_false_alarm['c025']:.3f}  Miss={agg_all_missed['c025']:.3f}  "
            f"SpkErr={agg_all_confusion['c025']:.3f}  total_ref={agg_all_total['c025']:.3f}s"
        )
    else:
        print("  collar=0.25  no reference speech accumulated")

    print(f"\nTotal reference speech from RTTM files: {agg_all_ref_speech:.3f} sec")
    print(f"Processed: {processed}  Skipped: {skipped}  Requested: {n_pick}  Available: {n_total}")


if __name__ == "__main__":
    main()
