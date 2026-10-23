# Session Notes: Babel Diarization with pyannote.audio

## Goal
Speaker diarization on IARPA Babel telephone data (25 corpora) using pyannote.audio, without converting `.sph` files. Evaluate baseline (community-1) vs fine-tuned segmentation per corpus. BP_101 annotations looked bad (transcripts mix silences with text), so VAD-derived RTTMs were built with pyannote VAD on each channel separately, guided by transcripts. Then the segmentation model was fine-tuned and trained from scratch on those labels at several training-data fractions and batch sizes (Oct 16-21). Next planned thread: embeddings trained on training languages, with held-out test languages.

## Key Paths
- Repo root / project dir: `/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/`
- Babel audio/transcripts (visible only inside container): `/projects/rps/map22/pichenylab/squash/babel_mount/babel/<corpus>/{conversational,scripted}/{dev,training,sub-train}/{audio,transcript_roman,transcription}`
- Existing reference RTTM root (`rttm_root`): `/projects/rps/map22/pichenylab/squash/babel_rttm`
- VAD pilot RTTM root: `/projects/rps/map22/pichenylab/squash/babel_vad_rttm_pilot` (layout: `<corpus>/<split>/rttm/<record>.rttm`)
- VAD-derived RTTMs for all of BP_101 (dev 60 + training 460 recordings): `/projects/rps/map22/pichenylab/squash/babel_vad_rttm_bp101`
- Large outputs (checkpoints, hypothesis RTTM dirs, logs, plots) are git-ignored; they live next to the scripts as `bp101_vadref_*`.
- Container image: `/share/apps/images/ubuntu-24.04.2.sif`
- Overlay: `/projects/rps/map22/pichenylab/pyannote-test/babel.ext3` (read-only in jobs; pip installs need a writable overlay)
- Env inside container: `source /ext3/env.sh; conda activate babel_diarization` (Python 3.12, torch 2.13+cu130, pyannote.audio 4.0.7)
- HF cache: `/scratch/map22/.huggingface`
- Slurm account: `torch_pr_1350_general`

## Commands Run (this stretch)
- `python3 -m py_compile make_babel_vad_rttm.py` (OK, after adding `instantiate`)
- User-run VAD pilot (succeeded):
  ```bash
  python3 make_babel_vad_rttm.py \
    --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
    --out-root /projects/rps/map22/pichenylab/squash/babel_vad_rttm_pilot \
    --corpora IARPA_BABEL_BP_101 --split dev \
    --limit-recordings 1 --sample-rate 16000
  ```
- Grep for prior `--rttm-root` values (confirmed `/projects/rps/map22/pichenylab/squash/babel_rttm`; the sbatch scripts set `RTTM_ROOT` to it).
- Visualization command (to be run by the user in the container):
  ```bash
  python3 visualize_babel_diarization.py \
    --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
    --rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
    --corpus IARPA_BABEL_BP_101 --split dev \
    --record-id BABEL_BP_101_10470_20111118_172644 \
    --hypothesis-rttm /projects/rps/map22/pichenylab/squash/babel_vad_rttm_pilot/IARPA_BABEL_BP_101/dev/rttm/BABEL_BP_101_10470_20111118_172644.rttm \
    --start 0 --duration 120 \
    --output bp101_vad_pilot_review.png
  chmod 644 bp101_vad_pilot_review.png
  ```

## Experiments Run (Oct 15-21)
All against the VAD-derived BP_101 RTTMs (`--rttm-root .../babel_vad_rttm_bp101`), dev = 60 recordings, community-1 pipeline with only the segmentation model swapped. Submit pattern:
```bash
sbatch --export=ALL,FRACTION=1.0,TAG=100pct_bs16,BATCH=16,WORKERS=8 -J <name> -o <out> -e <err> bp101_vadref_scratch_frac.sbatch
sbatch --export=ALL,FRACTION=1.0,TAG=100pct_bs16,BATCH=16,WORKERS=8 -J <name> -o <out> -e <err> bp101_vadref_finetune_frac.sbatch
```
- `bp101_vad_rttm_gen.sbatch`: generate VAD RTTMs for BP_101 dev and training (about 1 h).
- `bp101_vadref_dev_finetune_eval.sbatch`: baseline, 10% fine-tune (batch 4, 5 epochs, lr 1e-4), fine-tuned inference.
- `bp101_vadref_scratch_*`: `--from-scratch` segmentation training (30 epochs, lr 1e-3); fractions 0.1/0.2/0.5/1.0, batch 4 and 16.
- `bp101_vadref_finetune_frac.sbatch`: fine-tuning at fractions 0.1/0.2/0.5/1.0 with batch 16 (5 epochs, lr 1e-4).
- Analysis: `speaker_change_eval.py --ref-dir <vad rttm dev dir> --hyp-dirs <hyp dirs> --tolerance 0.5` (speaker-change recall/precision, pure Python).

Results, BP_101 dev, collar 0 (DER %, Confusion % in parentheses):

| Setup | 10% | 20% | 50% | 100% |
|---|---|---|---|---|
| Stock baseline | 24.75 (9.56) | | | |
| Fine-tuned, batch 4 | 20.83 (8.58) | | | |
| Fine-tuned, batch 16 | 21.24 (8.77) | 20.35 (8.21) | 19.07 (7.33) | 18.36 (6.94) |
| From scratch, batch 4 | 30.34 (16.57) | 27.89 (14.79) | 29.01 (16.17) | cancelled |
| From scratch, batch 16 | 27.30 (12.62) | 27.68 (15.03) | 23.09 (11.36) | 21.45 (10.02) |

Findings:
- Against the old whole-turn RTTMs, baseline Miss was 57%; against VAD-derived RTTMs it is 7.8%. The old fine-tuned 9.99% DER was misleading (it learned that silence counts as speech).
- Fine-tuning improves steadily with data and is better than from scratch at every fraction; the gap shrinks from about 6 DER points at 10% to 3 at 100%.
- Batch size 4 made from-scratch training look data-insensitive; batch 16 fixed that. Batch size barely matters for fine-tuning.
- Remaining errors are mostly Confusion (clustering/embedding stage). Worst recordings collapse two voices into one speaker (e.g. 95120, 11982). In 76192 the outLine reference appears to contain bleed from inLine, which the per-channel VAD marks as speech.
- `num_speakers` is not set in any run (pyannote estimates the count).
- The first 100% batch-4 job was cancelled by the system at 2 h 13 min, probably low GPU utilisation. Fix: preload training audio in the parent process, `pin_memory`, persistent workers, batch 16 with 8 workers (about 4.5x faster epochs).
- All results are single runs (seed 42); fractions are independent random samples, not nested.

## Files Changed / Created
- `run_babel_inference_and_finetune.py`: `--from-scratch` (reinitialises layers; the two SincNet filterbank tensors keep pretrained values and are logged), dataset `preload()`, `pin_memory`, persistent workers.
- `visualize_babel_diarization.py`: now plots inLine and outLine waveforms in separate panels on a shared amplitude scale plus reference and hypothesis RTTMs.
- New: `speaker_change_eval.py`, `bp101_vad_rttm_gen.sbatch`, `bp101_vadref_dev_finetune_eval.sbatch`, `bp101_vadref_scratch_dev_eval.sbatch`, `bp101_vadref_scratch_frac.sbatch`, `bp101_vadref_finetune_frac.sbatch`.
- `make_babel_vad_rttm.py` (new): per-channel pyannote VAD at 16 kHz, subtracts transcript blocks that hold `<no-speech>` but no lexical text, writes a two-speaker RTTM (`<record>_inLine` / `<record>_outLine`). Latest fix: `load_pipeline` now calls `VoiceActivityDetection(...).instantiate({onset 0.8104, offset 0.4807, min_duration_on 0.0554, min_duration_off 0.0979})` using the official `pyannote/voice-activity-detection` config values.
- Earlier in the session (unchanged this stretch): `make_babel_merged_rttm.py`, `run_babel_inference_and_finetune.py`, `run_babel_inference_fraction.py` (+ backup), `visualize_babel_diarization.py`, `compare_babel_channel_levels.py`, `plot_babel_*.py`, and the sbatch scripts (`bp101_dev_finetune_eval.sbatch`, `next4_dev_finetune.sbatch`, `remaining20_dev_finetune.sbatch`, `diarize_all_*.sbatch`).

## Current Status
- Baseline and fine-tuned dev inference is done for all 25 corpora (10% of training). Summaries are in `diarize_all_dev_totals_collar0.tsv`, `diarize_all_dev_totals_collar025.tsv` and `dev_baseline_vs_finetuned_collar0.csv`.
- BP_101 baseline DER is about 58%, mostly Miss (about 57%). Likely cause: the transcript-based RTTM counts every timestamped interval containing words as speech, which overstates speech for BP_101. The outLine channel is also about 7 dB quieter than inLine in the recording examined.
- VAD RTTMs exist for all BP_101 dev and training recordings, and the batch-size and data-fraction sweeps for both fine-tuning and from-scratch training are complete (see Experiments). Best so far: fine-tuned on 100% of training at batch 16, DER 18.36% (Confusion 6.94%) vs 24.75% for the stock baseline.
- References are pseudo-labels, so DER values are estimates relative to the VAD output.

## Next Steps
1. Decide on the language split (training vs held-out test languages) and extend VAD RTTM generation to those corpora.
2. Speaker embeddings: Babel filenames do not identify callers across calls (checked BP_101, BP_104, OP1_102: most IDs appear once), so use a within-call contrastive objective (the other channel of the same call as the hard negative) and fine-tune the stock embedding. community-1 clustering is tied to the stock embedding space (PLDA, to be verified in the pipeline config), so retrain PLDA or use cosine clustering with a tuned threshold on training-language dev data.
3. Cheaper first check: tune the clustering threshold with the stock embedding.
4. Reduce channel bleed in the VAD references (suppress speech on one channel when the other is much louder).
5. Repeat with more seeds, and optionally more epochs for the batch-16 fine-tunes (still improving at 100%).

## Reminders
- Don't launch Singularity or long jobs from the agent. The user pastes and runs commands in their own container terminal.
- The agent's login shell has no torch and cannot see `babel_mount`.
- The overlay is read-only, so `pip install` fails; `silero-vad` and `webrtcvad-wheels` are not installed.
- Only about two GPU jobs per user run at once (`QOSMaxGRESPerUser`); GPU jobs with low utilisation may be cancelled after about 2 hours.
- The agent shell has no numpy, so analysis scripts that run there must be pure Python.
