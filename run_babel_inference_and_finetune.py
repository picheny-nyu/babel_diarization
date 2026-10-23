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

Usage (inference, default mode):
  python run_babel_inference_and_finetune.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
      --corpora IARPA_BABEL_OP3_401 \
      --split dev \
    --inference-fraction 0.1 \
      --seed 42 \
      --model pyannote/speaker-diarization-community-1

Usage (fine-tune the community pipeline's segmentation model):
  python run_babel_inference_and_finetune.py \
      --mode finetune \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
      --corpora IARPA_BABEL_OP3_401 \
      --split training \
    --finetune-fraction 0.1 \
      --epochs 5 \
      --lr 1e-4 \
    --base-pipeline pyannote/speaker-diarization-community-1 \
      --output-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/finetune_out

Note: only the segmentation sub-model extracted from the selected base pipeline
is fine-tuned; embedding/clustering remain unchanged.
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
import torch.utils.data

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


def collect_and_select(
    args: argparse.Namespace, selected_keys: List[str]
) -> Tuple[List[Tuple[str, str, Path, Path, Path]], int, int]:
    """Scan corpora/split for paired audio+RTTM and select a subset (keys or fraction).

    Shared by both --mode infer and --mode finetune so selection logic stays in one place.
    """
    all_items: List[Tuple[str, str, Path, Path, Path]] = []

    print("[scan] collecting paired recordings and RTTM matches...", flush=True)
    for corpus in get_corpora(args.babel_root, args.corpora):
        corpus_dir = args.babel_root / corpus
        if not corpus_dir.exists():
            continue

        for record_id, in_path, out_path in find_audio_pairs(corpus_dir, args.split):
            rttm_dir = args.rttm_root / corpus / args.split / "rttm"
            rttm_keys = [record_id]
            if record_id.startswith("BABEL_OP1_103_"):
                rttm_keys.append(record_id.replace("BABEL_OP1_103_", "BABEL_BP_103_", 1))

            rttm_path = next(
                (rttm_dir / f"{key}.rttm" for key in rttm_keys if (rttm_dir / f"{key}.rttm").is_file()),
                None,
            )
            if rttm_path is not None:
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

    return chosen, n_total, n_pick


def get_pipeline_segmentation_model(pipeline):
    """Extract the loaded segmentation model from a pyannote diarization pipeline."""
    segmentation = getattr(pipeline, "_segmentation", None)
    if segmentation is None:
        segmentation = getattr(pipeline, "segmentation", None)

    if segmentation is None:
        raise RuntimeError(
            "The loaded diarization pipeline exposes no segmentation component "
            "as '_segmentation' or 'segmentation'."
        )

    model = getattr(segmentation, "model", None)
    if model is None and isinstance(segmentation, torch.nn.Module):
        model = segmentation

    if model is None or not isinstance(model, torch.nn.Module):
        raise RuntimeError(
            "Could not extract a torch model from the pipeline's segmentation component "
            f"(component type: {type(segmentation).__name__})."
        )

    return model


def parse_rttm_segments_by_channel(
    rttm_path: Path,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], float]:
    """Read the two-speaker RTTM produced by make_babel_merged_rttm.py.

    Returns (segments_inLine, segments_outLine, total_duration_seconds).
    """
    segments_in: List[Tuple[float, float]] = []
    segments_out: List[Tuple[float, float]] = []
    total_duration = 0.0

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
            total_duration = max(total_duration, end)

            if speaker.endswith("_inLine"):
                segments_in.append((start, end))
            elif speaker.endswith("_outLine"):
                segments_out.append((start, end))

    return segments_in, segments_out, total_duration


class BabelSegmentationDataset(torch.utils.data.Dataset):
    """Fixed-length chunks built from merged Babel audio and two-speaker RTTM references.

    Each selected recording's merged waveform is decoded and cached in memory on
    first access; use --fraction / --keys-file to bound memory use for large splits.
    """

    def __init__(
        self,
        items: List[Tuple[str, str, Path, Path, Path]],
        chunk_duration: float,
        chunk_stride: float,
        merge_sample_rate: int,
    ):
        self.items = items
        self.chunk_duration = chunk_duration
        self.chunk_stride = chunk_stride if chunk_stride > 0.0 else chunk_duration
        self.merge_sample_rate = merge_sample_rate
        self._cache: Dict[int, Tuple[torch.Tensor, int, List[Tuple[float, float]], List[Tuple[float, float]]]] = {}
        self.index: List[Tuple[int, float]] = []

        for item_idx, (_, record_id, _, _, rttm_path) in enumerate(items):
            _, _, total_duration = parse_rttm_segments_by_channel(rttm_path)
            if total_duration <= 0.0:
                continue

            if total_duration <= chunk_duration:
                self.index.append((item_idx, 0.0))
                continue

            start = 0.0
            while start < total_duration:
                chunk_start = min(start, max(0.0, total_duration - chunk_duration))
                self.index.append((item_idx, chunk_start))
                if chunk_start + chunk_duration >= total_duration:
                    break
                start += self.chunk_stride

    def __len__(self) -> int:
        return len(self.index)

    def _get_cached(self, item_idx: int):
        if item_idx not in self._cache:
            _, record_id, in_path, out_path, rttm_path = self.items[item_idx]
            waveform, sr = load_merge_waveform(
                in_path, out_path, record_id, target_sample_rate=self.merge_sample_rate
            )
            segments_in, segments_out, _ = parse_rttm_segments_by_channel(rttm_path)
            self._cache[item_idx] = (waveform, sr, segments_in, segments_out)
        return self._cache[item_idx]

    def preload(self) -> None:
        """Decode every selected recording in the parent so forked workers share one copy."""
        for item_idx in sorted({item_idx for item_idx, _ in self.index}):
            self._get_cached(item_idx)

    def __getitem__(self, idx: int) -> Dict:
        item_idx, chunk_start = self.index[idx]
        waveform, sr, segments_in, segments_out = self._get_cached(item_idx)
        chunk_end = chunk_start + self.chunk_duration
        segments_in = [s for s in segments_in if s[1] > chunk_start and s[0] < chunk_end]
        segments_out = [s for s in segments_out if s[1] > chunk_start and s[0] < chunk_end]

        start_sample = int(round(chunk_start * sr))
        num_samples = int(round(self.chunk_duration * sr))
        chunk = waveform[:, start_sample : start_sample + num_samples]
        if chunk.shape[1] < num_samples:
            chunk = torch.nn.functional.pad(chunk, (0, num_samples - chunk.shape[1]))

        return {
            "waveform": chunk,
            "chunk_start": chunk_start,
            "segments_in": segments_in,
            "segments_out": segments_out,
        }


def collate_finetune_batch(batch: List[Dict]) -> Dict:
    return {
        "waveform": torch.stack([item["waveform"] for item in batch], dim=0),
        "chunk_start": [item["chunk_start"] for item in batch],
        "segments_in": [item["segments_in"] for item in batch],
        "segments_out": [item["segments_out"] for item in batch],
    }


def build_multilabel_targets(
    segments_in: List[Tuple[float, float]],
    segments_out: List[Tuple[float, float]],
    chunk_start: float,
    chunk_duration: float,
    num_frames: int,
) -> torch.Tensor:
    """Frame-level (num_frames, 2) binary speaker-activity targets for one chunk."""
    targets = torch.zeros(num_frames, 2)
    frame_duration = chunk_duration / num_frames

    for speaker_idx, segments in enumerate((segments_in, segments_out)):
        for seg_start, seg_end in segments:
            rel_start = max(0.0, seg_start - chunk_start)
            rel_end = min(chunk_duration, seg_end - chunk_start)
            if rel_end <= rel_start:
                continue
            f0 = int(rel_start / frame_duration)
            f1 = min(num_frames, int(round(rel_end / frame_duration)))
            if f1 > f0:
                targets[f0:f1, speaker_idx] = 1.0

    return targets


def _spec_value(specifications, names):
    for name in names:
        if isinstance(specifications, dict) and name in specifications:
            return specifications[name]
        value = getattr(specifications, name, None)
        if value is not None:
            return value
    return None


def _infer_powerset_dimensions(output_classes: int, num_speakers: Optional[int]):
    import math

    speaker_counts = [num_speakers] if num_speakers else range(2, 9)
    matches = []
    for count in speaker_counts:
        for max_active in range(1, count + 1):
            class_count = sum(math.comb(count, active) for active in range(max_active + 1))
            if class_count == output_classes:
                matches.append((count, max_active))
    return matches[0] if len(matches) == 1 else None


def try_build_powerset(model, output_classes: Optional[int] = None):
    """Build the model's Powerset codec, or return None for non-powerset outputs."""
    specs = getattr(model, "specifications", None)
    if isinstance(specs, (list, tuple)):
        specs = specs[0] if specs else None

    powerset_enabled = _spec_value(specs, ("powerset",)) if specs is not None else False
    if isinstance(powerset_enabled, str):
        powerset_enabled = powerset_enabled.lower() in {"true", "1", "yes"}
    if not powerset_enabled:
        return None

    try:
        from pyannote.audio.utils.powerset import Powerset
    except Exception as exc:
        raise RuntimeError(
            "Segmentation model reports a powerset output but "
            "pyannote.audio.utils.powerset.Powerset could not be imported."
        ) from exc

    num_speakers = _spec_value(
        specs, ("num_speakers", "num_speaker_classes", "speaker_count")
    )
    if num_speakers is None:
        classes = _spec_value(specs, ("classes",))
        if classes is not None:
            num_speakers = len(classes)

    max_speakers_per_chunk = _spec_value(
        specs,
        (
            "max_speakers_per_chunk",
            "max_speakers_per_frame",
            "powerset_max_classes",
            "max_set_size",
        ),
    )

    if output_classes is not None and (
        num_speakers is None or max_speakers_per_chunk is None
    ):
        inferred = _infer_powerset_dimensions(output_classes, num_speakers)
        if inferred is not None:
            num_speakers, max_speakers_per_chunk = inferred

    if num_speakers is None or max_speakers_per_chunk is None:
        detail = {
            "specifications_type": type(specs).__name__ if specs is not None else None,
            "specification_fields": list(specs.keys()) if isinstance(specs, dict) else list(vars(specs)) if specs is not None and hasattr(specs, "__dict__") else [],
            "output_classes": output_classes,
        }
        raise RuntimeError(
            "Could not determine powerset dimensions from the segmentation model. "
            f"Model details: {detail}"
        )

    powerset = Powerset(int(num_speakers), int(max_speakers_per_chunk))
    if not hasattr(powerset, "to_powerset"):
        raise RuntimeError(
            "Installed pyannote.audio Powerset has no to_powerset() method; the "
            "fine-tuning loss needs updating for this pyannote.audio version."
        )

    codec_size = getattr(powerset, "powerset_size", None)
    if codec_size is None:
        codec_size = getattr(powerset, "num_powerset_classes", None)
    if codec_size is not None and output_classes is not None and int(codec_size) != output_classes:
        raise RuntimeError(
            "Inferred powerset dimensions do not match model output: "
            f"codec has {codec_size} classes, model emits {output_classes}."
        )

    return powerset, int(num_speakers)


def pit_segmentation_loss(logits: torch.Tensor, targets: torch.Tensor, powerset) -> torch.Tensor:
    """Permutation-invariant loss over the 2-speaker label ordering.

    'speaker A' vs 'speaker B' ordering is arbitrary per chunk, so both
    permutations are tried and the cheaper one is kept.
    """
    import torch.nn.functional as F

    if powerset is None:
        num_speakers = logits.shape[-1]
    else:
        _, num_speakers = powerset

    if targets.shape[-1] < num_speakers:
        targets = torch.nn.functional.pad(targets, (0, num_speakers - targets.shape[-1]))
    elif targets.shape[-1] > num_speakers:
        raise ValueError(
            f"RTTM has {targets.shape[-1]} speaker targets but model supports {num_speakers}."
        )

    swapped = targets.clone()
    swapped[..., :2] = targets[..., [1, 0]]
    permutations = [targets, swapped]
    losses = []

    for permuted in permutations:
        if powerset is not None:
            powerset_codec, _ = powerset
            onehot = powerset_codec.to_powerset(permuted.detach().cpu())
            class_indices = onehot.argmax(dim=-1).to(logits.device)
            per_sample = F.cross_entropy(
                logits.transpose(1, 2), class_indices, reduction="none"
            ).mean(dim=1)
        else:
            probs = torch.sigmoid(logits)
            per_sample = F.binary_cross_entropy(probs, permuted, reduction="none").mean(dim=(1, 2))
        losses.append(per_sample)

    stacked = torch.stack(losses, dim=0)
    return stacked.min(dim=0).values.mean()


def save_model_checkpoint(model, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "segmentation_state_dict.pt")
    save_pretrained = getattr(model, "save_pretrained", None)
    if callable(save_pretrained):
        try:
            save_pretrained(str(out_dir))
        except Exception:
            pass


def load_finetuned_segmentation_weights(pipeline, checkpoint_path: Path) -> None:
    """Load a saved segmentation state dict into a base pipeline's segmentation model."""
    model = get_pipeline_segmentation_model(pipeline)

    if checkpoint_path.is_dir():
        candidates = [
            checkpoint_path / "segmentation_state_dict.pt",
            checkpoint_path / "pytorch_model.bin",
        ]
        checkpoint_file = next((p for p in candidates if p.is_file()), None)
        if checkpoint_file is None:
            raise FileNotFoundError(
                f"No segmentation_state_dict.pt or pytorch_model.bin found in {checkpoint_path}"
            )
    else:
        checkpoint_file = checkpoint_path
        if not checkpoint_file.is_file():
            raise FileNotFoundError(f"Fine-tuned checkpoint not found: {checkpoint_file}")

    try:
        state = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(checkpoint_file, map_location="cpu")

    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint/model parameter mismatch for {checkpoint_file}: "
            f"missing={list(missing)[:8]}, unexpected={list(unexpected)[:8]}"
        )

    print(f"[init] loaded fine-tuned segmentation weights from {checkpoint_file}", flush=True)


def run_finetune(args: argparse.Namespace, selected_keys: List[str]) -> None:
    """Fine-tune the segmentation sub-model on merged Babel inLine+outLine audio.

    Only the segmentation model is trained; the community-1 pipeline's
    embedding/clustering stages are untouched.
    """
    if args.output_dir is None:
        raise ValueError("--output-dir is required when --mode finetune")

    print("[init] importing pyannote Pipeline...", flush=True)
    try:
        from pyannote.audio import Pipeline
    except Exception as exc:
        raise RuntimeError(
            "Failed to import pyannote.audio Pipeline. Check torch/torchaudio/pyannote versions."
        ) from exc

    _ = get_torchaudio()
    configure_torchaudio_backend()

    chosen, n_total, n_pick = collect_and_select(args, selected_keys)
    print(f"[finetune] training on {n_pick} of {n_total} available recordings.", flush=True)

    dataset = BabelSegmentationDataset(
        items=chosen,
        chunk_duration=args.chunk_duration,
        chunk_stride=args.chunk_stride,
        merge_sample_rate=args.merge_sample_rate,
    )
    if len(dataset) == 0:
        raise RuntimeError("No training chunks were built; check RTTM contents and --chunk-duration.")

    print(
        f"[finetune] built {len(dataset)} training chunks "
        f"({args.chunk_duration:.2f}s each, stride={dataset.chunk_stride:.2f}s).",
        flush=True,
    )

    preload_t0 = time.perf_counter()
    dataset.preload()
    print(f"[finetune] preloaded audio in {time.perf_counter() - preload_t0:.1f}s", flush=True)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_finetune_batch,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    print(f"[init] loading base diarization pipeline: {args.base_pipeline}", flush=True)
    pipeline = load_pipeline(Pipeline, args.base_pipeline, args.hf_token)
    model = get_pipeline_segmentation_model(pipeline)
    print(
        f"[init] extracted segmentation model from {args.base_pipeline}: {type(model).__name__}",
        flush=True,
    )

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[init] requested cuda but CUDA is unavailable; falling back to cpu", flush=True)
        device = "cpu"

    if args.from_scratch:
        torch.manual_seed(args.seed)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        reset_count = 0
        for module in model.modules():
            reset = getattr(module, "reset_parameters", None)
            if callable(reset):
                reset()
                reset_count += 1
        # Modules without reset_parameters (e.g. the SincNet filterbank) keep pretrained values.
        unchanged = [
            name for name, p in model.named_parameters()
            if p.numel() > 1 and torch.equal(p.detach(), before[name])
        ]
        print(
            f"[init] --from-scratch: reinitialized {reset_count} modules; "
            f"{len(unchanged)} of {len(before)} parameter tensors unchanged: {unchanged}",
            flush=True,
        )

    model = model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.perf_counter()
        running_loss = 0.0
        num_batches = 0
        powerset = None
        powerset_initialized = False

        for batch in loader:
            waveform = batch["waveform"].to(device)

            optimizer.zero_grad()
            logits = model(waveform)
            if not powerset_initialized:
                powerset = try_build_powerset(model, output_classes=logits.shape[-1])
                if powerset is not None:
                    print(
                        f"[finetune] powerset output: {logits.shape[-1]} classes, "
                        f"{powerset[1]} speaker tracks; using powerset-aware loss.",
                        flush=True,
                    )
                else:
                    print(
                        f"[finetune] non-powerset output: {logits.shape[-1]} speaker tracks; "
                        "using multilabel BCE loss.",
                        flush=True,
                    )
                powerset_initialized = True
            num_frames = logits.shape[1]

            targets = torch.stack(
                [
                    build_multilabel_targets(
                        segments_in, segments_out, chunk_start, args.chunk_duration, num_frames
                    )
                    for segments_in, segments_out, chunk_start in zip(
                        batch["segments_in"], batch["segments_out"], batch["chunk_start"]
                    )
                ],
                dim=0,
            ).to(device)

            loss = pit_segmentation_loss(logits, targets, powerset)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.detach())
            num_batches += 1

        epoch_elapsed = time.perf_counter() - epoch_t0
        mean_loss = running_loss / max(1, num_batches)
        print(
            f"[finetune] epoch {epoch}/{args.epochs}  mean_loss={mean_loss:.4f}  "
            f"batches={num_batches}  elapsed={epoch_elapsed:.1f}s",
            flush=True,
        )

        checkpoint_dir = args.output_dir / f"epoch_{epoch:03d}"
        save_model_checkpoint(model, checkpoint_dir)
        print(f"[finetune] saved checkpoint to {checkpoint_dir}", flush=True)

    final_dir = args.output_dir / "final"
    save_model_checkpoint(model, final_dir)
    print(f"[finetune] training complete. Final checkpoint: {final_dir}", flush=True)
    print(
        "[finetune] NOTE: only the segmentation model was fine-tuned; the "
        "embedding/clustering stages of the community-1 pipeline remain stock. "
        "To use this checkpoint for inference you must assemble a custom "
        "pipeline that points its segmentation stage at this checkpoint.",
        flush=True,
    )


def main() -> None:
    print("[boot] run_babel_inference_and_finetune.py starting...", flush=True)

    parser = argparse.ArgumentParser(description="Run Babel inference (default) or fine-tune the segmentation model on merged channels.")
    parser.add_argument(
        "--mode",
        choices=["infer", "finetune"],
        default="infer",
        help="'infer' runs diarization + DER metrics (default). 'finetune' fine-tunes the segmentation model.",
    )
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--rttm-root", type=Path, required=True)
    parser.add_argument("--corpora", type=str, default=None)
    parser.add_argument("--split", choices=["dev", "eval", "training", "sub-train"], required=True)
    parser.add_argument(
        "--inference-fraction",
        type=float,
        default=1.0,
        help="Fraction of selected recordings used in --mode infer (default: 1.0).",
    )
    parser.add_argument(
        "--finetune-fraction",
        type=float,
        default=1.0,
        help="Fraction of selected recordings used in --mode finetune (default: 1.0).",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=None,
        help="Legacy override for the fraction of the selected mode; prefer --inference-fraction or --finetune-fraction.",
    )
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
        help="Resample each channel to this rate before merging (default: 16000).",
    )
    parser.add_argument(
        "--base-pipeline",
        type=str,
        default="pyannote/speaker-diarization-community-1",
        help="Diarization pipeline whose segmentation model is fine-tuned (--mode finetune only).",
    )
    parser.add_argument(
        "--finetuned-segmentation-checkpoint",
        type=Path,
        default=None,
        help="Load fine-tuned segmentation weights for inference; accepts a checkpoint directory or state-dict file.",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Fine-tuning epochs (--mode finetune only).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Fine-tuning learning rate (--mode finetune only).")
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Reinitialize the segmentation weights before training instead of fine-tuning (--mode finetune only).",
    )
    parser.add_argument(
        "--chunk-duration",
        type=float,
        default=5.0,
        help="Training chunk duration in seconds (--mode finetune only).",
    )
    parser.add_argument(
        "--chunk-stride",
        type=float,
        default=0.0,
        help="Stride between training chunks in seconds; 0 means stride=chunk-duration (--mode finetune only).",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Fine-tuning batch size (--mode finetune only).")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count (--mode finetune only).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save fine-tuned segmentation checkpoints; required for --mode finetune.",
    )
    parser.add_argument(
        "--run-label",
        type=str,
        default=None,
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

    if not 0.0 < args.inference_fraction <= 1.0:
        raise ValueError("--inference-fraction must be in (0, 1].")
    if not 0.0 < args.finetune_fraction <= 1.0:
        raise ValueError("--finetune-fraction must be in (0, 1].")

    mode_fraction = (
        args.finetune_fraction if args.mode == "finetune" else args.inference_fraction
    )
    if args.fraction is not None:
        if not 0.0 < args.fraction <= 1.0:
            raise ValueError("--fraction must be in (0, 1].")
        mode_fraction = args.fraction
        print(
            "[args] --fraction is the legacy override; prefer the mode-specific fraction flag.",
            flush=True,
        )
    args.fraction = mode_fraction

    selected_keys = parse_keys(args.keys, args.keys_file)

    if args.run_label is None:
        args.run_label = (
            "fine-tuned community pipeline"
            if args.finetuned_segmentation_checkpoint is not None
            else "baseline (stock community-1)"
        )

    if args.quiet_pooling_warning:
        warnings.filterwarnings(
            "ignore",
            message=r"std\(\): degrees of freedom is <= 0.*",
            category=UserWarning,
        )

    if args.mode == "finetune":
        run_finetune(args, selected_keys)
        return

    print("[init] importing pyannote components...", flush=True)

    Pipeline, DiarizationErrorRate = import_pyannote_components()
    print("[init] importing torchaudio...", flush=True)
    _ = get_torchaudio()
    configure_torchaudio_backend()
    print(f"[init] loading pipeline: {args.model}", flush=True)
    pipeline = load_pipeline(Pipeline, args.model, args.hf_token)
    if args.finetuned_segmentation_checkpoint is not None:
        load_finetuned_segmentation_weights(
            pipeline, args.finetuned_segmentation_checkpoint
        )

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

    chosen, n_total, n_pick = collect_and_select(args, selected_keys)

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
