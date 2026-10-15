#!/usr/bin/env python3
"""Create VAD-derived two-speaker RTTMs from Babel's separate channels."""

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

TORCHAUDIO = None


def get_torchaudio():
    global TORCHAUDIO
    if TORCHAUDIO is None:
        import torchaudio
        TORCHAUDIO = torchaudio
    return TORCHAUDIO


def load_pipeline(Pipeline, model_name: str, token: Optional[str]):
    if model_name == "pyannote/voice-activity-detection":
        from pyannote.audio import Model
        from pyannote.audio.pipelines import VoiceActivityDetection

        model_args = {"revision": "Interspeech2021"}
        if token is not None:
            model_args["token"] = token
        try:
            segmentation = Model.from_pretrained("pyannote/segmentation", **model_args)
        except TypeError:
            if token is None:
                raise
            model_args.pop("token", None)
            model_args["use_auth_token"] = token
            segmentation = Model.from_pretrained("pyannote/segmentation", **model_args)

        pipeline = VoiceActivityDetection(segmentation=segmentation)
        # Hyperparameters from the published pyannote/voice-activity-detection config.yaml.
        pipeline.instantiate(
            {
                "min_duration_off": 0.09791355693027545,
                "min_duration_on": 0.05537587440407595,
                "offset": 0.4806866463041527,
                "onset": 0.8104268538848918,
            }
        )
        return pipeline

    if token is None:
        return Pipeline.from_pretrained(model_name)
    try:
        return Pipeline.from_pretrained(model_name, token=token)
    except TypeError:
        return Pipeline.from_pretrained(model_name, use_auth_token=token)


def find_audio_pairs(corpus_dir: Path, split: str):
    suffix = re.compile(r"^(?P<key>.+)_(?P<channel>inline|outline)$", re.IGNORECASE)
    pairs = []
    for branch in ("conversational", "scripted"):
        audio_dir = corpus_dir / branch / split / "audio"
        if not audio_dir.is_dir():
            continue
        channels = {"inline": {}, "outline": {}}
        for path in sorted(audio_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".sph", ".wav"}:
                continue
            match = suffix.match(path.stem)
            if match:
                channel = match.group("channel").lower()
                channels[channel].setdefault(match.group("key"), path)
        for record_id in sorted(channels["inline"].keys() & channels["outline"].keys()):
            pairs.append((branch, record_id, channels["inline"][record_id], channels["outline"][record_id]))
    return pairs


def find_transcript_paths(corpus_dir: Path, split: str, branch: str, record_id: str):
    base = corpus_dir / branch / split
    roman = base / "transcript_roman"
    transcription = base / "transcription"
    transcript_dir = roman if roman.is_dir() else transcription
    if not transcript_dir.is_dir():
        return None, None

    aliases = [record_id]
    if record_id.startswith("BABEL_OP1_103_"):
        aliases.append(record_id.replace("BABEL_OP1_103_", "BABEL_BP_103_", 1))

    found = {}
    for channel in ("inLine", "outLine"):
        for key in aliases:
            path = transcript_dir / f"{key}_{channel}.txt"
            if path.is_file():
                found[channel] = path
                break
    return found.get("inLine"), found.get("outLine")


def transcript_silence_blocks(path: Optional[Path]) -> List[Tuple[float, float]]:
    """Return coarse timestamp blocks that contain <no-speech> but no lexical text."""
    if path is None:
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks = []
    current_start = None
    buffered = []
    timestamp = re.compile(r"^\[\s*([0-9]+(?:\.[0-9]+)?)\s*\]$")

    def flush(end_time: float):
        if current_start is None:
            return
        text = " ".join(buffered)
        has_no_speech = re.search(r"<\s*no-speech\s*>", text, re.IGNORECASE) is not None
        without_tags = re.sub(r"<[^>]*>", " ", text)
        without_unknown = without_tags.replace("(())", " ")
        has_lexical_text = re.search(r"\w", without_unknown, re.UNICODE) is not None
        if has_no_speech and not has_lexical_text and end_time > current_start:
            blocks.append((current_start, end_time))

    for line in lines:
        stripped = line.strip()
        match = timestamp.match(stripped)
        if match:
            current_time = float(match.group(1))
            flush(current_time)
            current_start = current_time
            buffered = []
        elif current_start is not None:
            buffered.append(stripped)

    return blocks


def extract_annotation(output):
    if hasattr(output, "get_timeline"):
        return output
    for attribute in ("annotation", "diarization", "speaker_diarization"):
        candidate = getattr(output, attribute, None)
        if candidate is not None and hasattr(candidate, "get_timeline"):
            return candidate
    if isinstance(output, dict):
        for key in ("annotation", "diarization", "speaker_diarization"):
            candidate = output.get(key)
            if candidate is not None and hasattr(candidate, "get_timeline"):
                return candidate
    if hasattr(output, "support"):
        return output
    raise TypeError(f"Unsupported VAD output type: {type(output)!r}")


def annotation_segments(output) -> List[Tuple[float, float]]:
    annotation = extract_annotation(output)
    timeline = annotation.get_timeline() if hasattr(annotation, "get_timeline") else annotation
    if hasattr(timeline, "support"):
        timeline = timeline.support()
    return [(float(segment.start), float(segment.end)) for segment in timeline]


def subtract_silences(
    speech: List[Tuple[float, float]], silence: List[Tuple[float, float]], audio_duration: float
) -> List[Tuple[float, float]]:
    result = []
    silence = sorted(silence)
    for speech_start, speech_end in speech:
        cursor = max(0.0, speech_start)
        speech_end = min(audio_duration, speech_end)
        if speech_end <= cursor:
            continue
        for silence_start, silence_end in silence:
            if silence_end <= cursor or silence_start >= speech_end:
                continue
            if silence_start > cursor:
                result.append((cursor, min(silence_start, speech_end)))
            cursor = max(cursor, silence_end)
            if cursor >= speech_end:
                break
        if cursor < speech_end:
            result.append((cursor, speech_end))
    return [(start, end) for start, end in result if end - start >= 0.03]


def save_pair_rttm(record_id: str, segments: List[Tuple[float, float, str]], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    segments.sort(key=lambda item: (item[0], item[1], item[2]))
    with path.open("w", encoding="utf-8") as output:
        for start, end, speaker in segments:
            duration = end - start
            if duration > 0:
                output.write(
                    f"SPEAKER {record_id} 1 {start:.3f} {duration:.3f} "
                    f"<NA> <NA> {speaker} <NA> <NA>\n"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babel-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--corpora", default="IARPA_BABEL_BP_101")
    parser.add_argument("--split", choices=("dev", "eval", "training", "sub-train"), default="dev")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-recordings", type=int, default=0, help="Limit pairs for a pilot; 0 processes all selected pairs.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--model", default="pyannote/voice-activity-detection")
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")
    if args.limit_recordings < 0:
        parser.error("--limit-recordings must be nonnegative")

    import random
    from pyannote.audio import Pipeline

    torchaudio = get_torchaudio()
    setter = getattr(torchaudio, "set_audio_backend", None)
    if callable(setter):
        try:
            setter("sox_io")
        except Exception:
            pass

    selected_corpora = [name.strip() for name in args.corpora.split(",") if name.strip()]
    pipeline = load_pipeline(Pipeline, args.model, args.hf_token)
    all_pairs = []
    corpus_dirs = {}
    for corpus in selected_corpora:
        corpus_dir = args.babel_root / corpus
        corpus_dirs[corpus] = corpus_dir
        if not corpus_dir.is_dir():
            print(f"[skip corpus] not found: {corpus_dir}")
            continue
        all_pairs.extend((corpus, *pair) for pair in find_audio_pairs(corpus_dir, args.split))

    if not all_pairs:
        raise RuntimeError("No paired audio found for the selected corpora and split.")
    random.seed(args.seed)
    if args.fraction < 1.0:
        count = max(1, round(len(all_pairs) * args.fraction))
        all_pairs = random.sample(all_pairs, count)
    all_pairs.sort(key=lambda item: (item[0], item[1]))
    if args.limit_recordings:
        all_pairs = all_pairs[:args.limit_recordings]

    print(f"Selected {len(all_pairs)} recording pairs; loading VAD model {args.model}.", flush=True)
    progress = 0
    for corpus, branch, record_id, inline_path, outline_path in all_pairs:
        transcript_in, transcript_out = find_transcript_paths(
            corpus_dirs[corpus], args.split, branch, record_id
        )
        silence_hints = {
            "inLine": transcript_silence_blocks(transcript_in),
            "outLine": transcript_silence_blocks(transcript_out),
        }
        recording_segments = []
        duration = None

        for channel, path in (("inLine", inline_path), ("outLine", outline_path)):
            waveform, source_rate = torchaudio.load(str(path))
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if source_rate != args.sample_rate:
                waveform = torchaudio.functional.resample(waveform, source_rate, args.sample_rate)
            duration = waveform.shape[1] / args.sample_rate

            output = pipeline({
                "waveform": waveform,
                "sample_rate": args.sample_rate,
                "uri": f"{record_id}_{channel}",
            })
            detected = annotation_segments(output)
            speech = subtract_silences(detected, silence_hints[channel], duration)
            speaker = f"{record_id}_{channel}"
            recording_segments.extend((start, end, speaker) for start, end in speech)

        output_path = args.out_root / corpus / args.split / "rttm" / f"{record_id}.rttm"
        save_pair_rttm(record_id, recording_segments, output_path)
        progress += 1
        print(
            f"[{progress}/{len(all_pairs)}] {corpus}/{record_id}: "
            f"VAD turns={len(recording_segments)}, transcript silence hints="
            f"{len(silence_hints['inLine']) + len(silence_hints['outLine'])}, saved={output_path}",
            flush=True,
        )

    print(f"Done. VAD-derived RTTMs written under {args.out_root}", flush=True)


if __name__ == "__main__":
    main()
