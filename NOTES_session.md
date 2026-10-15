# Session Notes: Babel Diarization with pyannote.audio

## Goal
Speaker diarization on IARPA Babel telephone data (25 corpora) using pyannote.audio, without converting `.sph` files. Evaluate baseline (community-1) vs fine-tuned segmentation per corpus. Latest thread: BP_101 annotations look bad (transcripts mix silences with text), so build VAD-derived RTTMs using pyannote VAD on single channels, guided by transcripts.

## Key Paths
- Repo root / project dir: `/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/`
- Babel audio/transcripts (visible only inside container): `/projects/rps/map22/pichenylab/squash/babel_mount/babel/<corpus>/{conversational,scripted}/{dev,training,sub-train}/{audio,transcript_roman,transcription}`
- Existing reference RTTM root (`rttm_root`): `/projects/rps/map22/pichenylab/squash/babel_rttm`
- VAD pilot RTTM root: `/projects/rps/map22/pichenylab/squash/babel_vad_rttm_pilot` (layout: `<corpus>/<split>/rttm/<record>.rttm`)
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

## Files Changed / Created
- `make_babel_vad_rttm.py` (new): per-channel pyannote VAD at 16 kHz, subtracts transcript blocks that hold `<no-speech>` but no lexical text, writes a two-speaker RTTM (`<record>_inLine` / `<record>_outLine`). Latest fix: `load_pipeline` now calls `VoiceActivityDetection(...).instantiate({onset 0.8104, offset 0.4807, min_duration_on 0.0554, min_duration_off 0.0979})` using the official `pyannote/voice-activity-detection` config values.
- Earlier in the session (unchanged this stretch): `make_babel_merged_rttm.py`, `run_babel_inference_and_finetune.py`, `run_babel_inference_fraction.py` (+ backup), `visualize_babel_diarization.py`, `compare_babel_channel_levels.py`, `plot_babel_*.py`, and the sbatch scripts (`bp101_dev_finetune_eval.sbatch`, `next4_dev_finetune.sbatch`, `remaining20_dev_finetune.sbatch`, `diarize_all_*.sbatch`).

## Current Status
- Baseline and fine-tuned dev inference is done for all 25 corpora (10% of training). Summaries are in `diarize_all_dev_totals_collar0.tsv`, `diarize_all_dev_totals_collar025.tsv` and `dev_baseline_vs_finetuned_collar0.csv`.
- BP_101 baseline DER is about 58%, mostly Miss (about 57%). Likely cause: the transcript-based RTTM counts every timestamped interval containing words as speech, which overstates speech for BP_101. The outLine channel is also about 7 dB quieter than inLine in the recording examined.
- The VAD RTTM pilot ran for 1 recording. The user reports it worked. The VAD output has not yet been compared with the reference.

## Next Steps
1. Run the visualization command above and check the VAD output against the reference.
2. If the VAD output looks right, run it on more BP_101 dev recordings (raise or drop `--limit-recordings`), then on training.
3. Re-run BP_101 baseline and fine-tune evaluation against the VAD RTTMs by passing the new root via `--rttm-root`.
4. Treat DER against VAD-derived RTTMs as an estimate, since they are pseudo-references.
5. Optionally apply the same approach to other corpora with similar annotation problems.

## Reminders
- Don't launch Singularity or long jobs from the agent. The user pastes and runs commands in their own container terminal.
- The agent's login shell has no torch and cannot see `babel_mount`.
- The overlay is read-only, so `pip install` fails; `silero-vad` and `webrtcvad-wheels` are not installed.
