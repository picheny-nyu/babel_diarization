# Session Notes: Babel Diarization with pyannote.audio

## Goal
Speaker diarization on IARPA Babel telephone data (25 corpora) using pyannote.audio, without converting `.sph` files. Evaluate baseline (community-1) vs fine-tuned segmentation per corpus. BP_101 annotations looked bad (transcripts mix silences with text), so VAD-derived RTTMs were built with pyannote VAD on each channel separately, guided by transcripts. The segmentation model was fine-tuned and trained from scratch on those labels at several training-data fractions and batch sizes (Oct 16-21). Since then (Oct 23-Nov 5): per-language fine-tunes for all 25 corpora against both the original and the VAD-derived references, VAD references generated for all languages, comparisons with Silero/WebRTC VAD, input-feature plots, analyses of where speaker confusion comes from, a count of embedded `<no-speech>` tags in the transcripts, a speaker-similarity analysis with the stock embedding (it predicts confusion), and a check of the Babel documentation for speaker identities. Next planned thread: embeddings fine-tuned on Babel (within-call contrastive objective) with held-out test languages.

## Key Paths
- Repo root / project dir: `/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/`
- Babel audio/transcripts (visible only inside container): `/projects/rps/map22/pichenylab/squash/babel_mount/babel/<corpus>/{conversational,scripted}/{dev,training,sub-train}/{audio,transcript_roman,transcription}`
- Existing reference RTTM root (`rttm_root`): `/projects/rps/map22/pichenylab/squash/babel_rttm`
- VAD pilot RTTM root: `/projects/rps/map22/pichenylab/squash/babel_vad_rttm_pilot` (layout: `<corpus>/<split>/rttm/<record>.rttm`)
- VAD-derived RTTMs for all of BP_101 (dev 60 + training 460 recordings): `/projects/rps/map22/pichenylab/squash/babel_vad_rttm_bp101`
- VAD-derived RTTMs for all 25 corpora (dev + training): `/projects/rps/map22/pichenylab/squash/babel_vad_rttm` (BP_101 is a symlink to the folder above). Files are named by audio id, so OP1_103 uses `BABEL_OP1_103_*` while its original RTTMs use `BABEL_BP_103_*`.
- Large outputs (checkpoints, hypothesis RTTM dirs, logs, plots) are git-ignored; they live next to the scripts as `bp101_vadref_*`, `<corpus>_perlang_*`, `<corpus>_vadref_*`, `perlang_*.out`, `perlangvad_*.out`, `vadgen_*.out`. Figures were copied to `/home/map22` (not in git).
- Also git-ignored (licensed Babel material or large audio): `babel_docs/` (README, `demographics.tsv`, lexicons, LSP PDFs for each corpus, 93 MB), `mixed_audio/` (26 summed dev WAVs, 439 MB, plus `manifest.csv`), `channel_audio/` (separate inLine/outLine WAVs for OP1_102 13450), `transcripts_op1_102/`, and every `*.wav`. Small result files are tracked: `confusion_analysis/`, `confusion_context_*/`, `speaker_similarity/*.csv`, `textgrids/`, `embedded_silence_*.txt`.
- Figures for the 26-recording set (BP_101 76192 and 95120, BP_106 61385, plus one recording for each of the other 23 languages, listed in `vad_compare_records.txt`) are in `/home/map22`: `vad_compare_all/`, `vad_merged/`, `hyp_tracks/`, `hyp_tracks_waveforms/` (OP1_102 13450 only), `context_confusion_delta*.png`, `confusion_analysis.png`.
- Storage (Oct 23): `/scratch` 4.70/5.00 TB (94%), `/home` 43/50 GB (85%, mostly `~/.cache`), `/projects` mount 3.2 TB free of 19 TB (shared). Nothing in `/scratch/map22` changed in the last 7 days except VS Code server files.
- Container image: `/share/apps/images/ubuntu-24.04.2.sif`
- Overlay: `/projects/rps/map22/pichenylab/pyannote-test/babel.ext3` (read-only in jobs; pip installs need a writable overlay)
- Env inside container: `source /ext3/env.sh; conda activate babel_diarization` (Python 3.12, torch 2.13+cu130, pyannote.audio 4.0.7)
- HF cache: `/scratch/map22/.huggingface`
- Slurm account: `torch_pr_1350_general`

## Early Pilot Commands (Oct 15)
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
- Remaining errors are mostly Confusion (see the confusion analysis below). Worst recordings collapse two voices into one speaker (e.g. 95120, 11982). In 76192 the outLine reference appears to contain bleed from inLine, which the per-channel VAD marks as speech; later analysis found no general link between reference overlap and confusion, so bleed explains at most some recordings.
- `num_speakers` is not set in any run (pyannote estimates the count).
- The first 100% batch-4 job was cancelled by the system at 2 h 13 min, probably low GPU utilisation. Fix: preload training audio in the parent process, `pin_memory`, persistent workers, batch 16 with 8 workers (about 4.5x faster epochs).
- All results are single runs (seed 42); fractions are independent random samples, not nested.

## Experiments Run (Oct 23-Nov 5)
All batch-16, 8 workers, 5 epochs, lr 1e-4, seed 42, fine-tuning on all training data and inference on all dev data; DER % at collar 0. Parameterised jobs: `sbatch --export=ALL,CORPUS=<corpus> -J <name> -o <out> -e <err> <script>.sbatch`.

**Per-language fine-tunes, original references** (`perlang_finetune.sbatch`, 24 corpora other than BP_101; logs `perlang_<corpus>.out`): mean over 24 languages DER baseline 40.08, 10% fine-tune 31.75, all-data fine-tune 27.76. Mean FA/Miss/Confusion: baseline 1.81/31.90/6.37, fine-tuned 7.81/12.98/6.97. Every language improves by 10-15.5 points, but Confusion is worse than baseline in 15 of 24. Best OP2_304 19.12, worst BP_106 33.59. Baseline Miss of about 32% suggests the original references overstate speech.

**VAD references for all languages** (`vad_rttm_gen_frac.sbatch`, 33-78 min per corpus, GPU): training counts match the original RTTMs everywhere; OP3_401 dev has 62 VAD RTTMs vs 186 originals (only 62 have both audio channels). Transcript silence hints are active in every corpus (mean about 176-229 per recording).

**Per-language fine-tunes, VAD references** (`perlang_finetune_vad.sbatch`: baseline, fine-tune, fine-tuned inference; logs `perlangvad_<corpus>.out`; BP_101 from its 100% batch-16 run): mean over the 24 languages DER baseline 27.94, fine-tuned 21.82 (original references: 40.08 and 27.76). Mean FA/Miss/Confusion: baseline 8.98/8.81/10.15, fine-tuned 4.70/9.12/7.99. Gains 3.3-8.2 points; Confusion improves in all 25 corpora. Best OP2_304 16.64 and BP_104 16.73; worst BP_106 32.06. VAD references are model-generated pseudo-labels, so lower DER measures agreement with them, not necessarily accuracy.

**Input features** (`plot_babel_fbank_tsne.py`, `plot_babel_feature_analysis.py`; CPU jobs `fbank_tsne.sbatch`, `feature_analysis.sbatch`; 80-dim Kaldi fbank approximating the WeSpeaker front end):
- Frame-level t-SNE of two speakers overlaps heavily. Non-speech frames are exact digital silence (log floor), and at least 10% of frames inside reference-speech segments (BP_106 61385) are too. The 4-8 kHz band is not empty for 8 kHz audio (probably resampling leakage, unverified).
- Segment-level (3 s windows, 830 windows, 24 languages) 10-NN purity: channel 0.58 (chance 0.50), language 0.15 (0.04), recording 0.11 (0.014). Features barely separate the two speakers.
- Mean subtraction over a chunk is dominated by silent frames; consider normalising over speech frames or adding dither.

**VAD comparison** (silero-vad and webrtcvad-wheels installed into the conda env via `singbabel`; `compare_vads.py`, `compare_vads_merged.py`; jobs `compare_vads.sbatch`, `compare_vads_all.sbatch`, `vad_merged.sbatch`; record list `vad_compare_records.txt`; 120 s timeline figures, tables in `compare_vads*.out`):
- Means over BP_101 76192, BP_101 95120, BP_106 61385: speech seconds pyannote 494, Silero (8 kHz) 465, WebRTC 780, original reference 913, VAD-derived reference 477. F1 vs raw pyannote: Silero 0.89, WebRTC 0.77. WebRTC is too permissive on this noise; Silero is slightly conservative on the quieter channel.
- Neither pyannote nor Silero removes apparent crosstalk on the quiet channel (76192, 95120). Merged-channel figures (summed waveform plus stacked inLine/outLine rows per source) exist for 26 recordings (`vad_merged/`).

**Confusion analysis** (VAD references, 1,583 dev recordings, 25 corpora; `analyze_confusion.py`, `confusion_analysis.sbatch`, outputs in `confusion_analysis/`): Confusion 10.03% (baseline) to 7.84% (fine-tuned) of reference speech.
- 98.6% of confusion is in single-speaker frames; reference overlap is 12.1% of speech and not related to per-recording confusion (Spearman -0.03 baseline, 0.07 fine-tuned).
- The worst 10% of recordings hold 40% of fine-tuned confusion. The worst ten are collapse-like (one channel recall at least 0.9, the other at most 0.1; about 41% confusion; baseline and fine-tuned nearly equal). One speaker's best-matched recall is below 0.5 in 22.2% of recordings (27.9% at baseline), holding 58.6% of confusion; below 0.2 in 9.1%. Only 45 recordings have a single hypothesis speaker.
- Per-language confusion tracks the share of collapse-like recordings (BP_106 45% and OP2_302 47% vs OP1_204, OP1_206, OP1_201 about 6%). Fine-tuning removed most collapse in OP1_204/206/201 but not in OP2_205/207/301/304.
- outLine is slightly more confused than inLine (8.5% vs 7.0% of its speech). Run length of confused stretches is limited by utterance length, so it does not distinguish collapse from flicker.

**Confusion by segment context** (`analyze_confusion_context.py`, `confusion_context.sbatch`, outputs in `confusion_context_0.25/` and `confusion_context_0.5/`): a segment is a contiguous run of reference speech on one channel; context (before_after) is whether the other speaker's reference speech is within 0.25 s before/after.
- Fine-tuned confusion rate: S_S 4.73%, S_N 8.27%, N_S 9.08%, N_N 8.02% (baseline 5.52, 9.81, 11.11, 10.80); relative reduction 14%, 16%, 18%, 26%. Share of confusion roughly matches share of speech (N_N 55.6%), so confusion is not concentrated at speaker changes. N_S is the highest-rate context in 15 of 25 languages. The 0.5 s window gives the same pattern.

**Hypothesis-track figures** (`plot_hyp_tracks.py`, `hyp_tracks.sbatch`; `plot_hyp_tracks_waveforms.py`, `hyp_tracks_waveforms.sbatch`): VAD-derived reference, baseline and fine-tuned hypothesis rows for the 26-recording set, 0-120 s, hypothesis speakers mapped to the two channels by best overlap (extra speakers in a gray strip). The waveform version adds inLine, outLine and sum on top. Seen in `OP1_102` 13450 (confusion 36.2% fine-tuned, 35.4% baseline): both channels are clean and separate, speech detection is right, but both models give nearly all outLine turns to the inLine speaker (outLine recall 0.13).

**Audio and TextGrid exports** (for listening and Praat): `make_mixed_audio.py` / `mixed_audio.sbatch` write the 26 summed mono 16 kHz WAVs (same sum the models receive; scaled per file if it would clip, factors in `mixed_audio/manifest.csv`); `make_channel_audio.py` / `channel_audio.sbatch` write the separate channels (same scale, so inLine + outLine = mixed); `rttm_to_textgrid.py` writes a four-tier TextGrid (Reference speaker 1/2, Fine-tune speaker 1/2) for OP1_102 13450 into `textgrids/`; `get_transcripts.sbatch` copies that recording's romanized and original-script transcripts (`transcripts_op1_102/`, interleaved text in `/home/map22/conversation_op1_102_13450*.txt`). Language 102 is Assamese. sftp batch files: `download_mixed_audio.sftp` (project dir) and two small ones in `/home/map22`.

**Embedded `<no-speech>` tags** (`count_embedded_silence.py`, `embedded_silence.sbatch`; results `embedded_silence_conversational.txt`): silences are NOT clearly marked in the other corpora. Share of text segments that also contain an embedded `<no-speech>` (conversational dev): median 20.8%, range 4.3-80.7%; highest BP_101 80.7, BP_107 54.0, OP3_402 44.9, OP1_204 42.5; lowest OP2_205 4.3, OP1_102 5.8; 20 of 25 languages at 10% or more. Embedded tags carry no timing, so they cannot be used directly. The VAD references ignore them: the pyannote VAD runs once on each whole channel, and the transcript only removes whole segments that contain just `<no-speech>`. Pauses inside text segments are removed only if the VAD sees them (gaps under about 0.1 s are bridged). Untested check: VAD coverage of segments with vs without embedded tags. Training-set sizes differ by language (242-460 recordings; BP_101 has the most conversational training recordings, 460), which confounds cross-language comparisons.

**Speaker similarity** (`speaker_similarity.py`, `speaker_similarity.sbatch`, 12 min on GPU for 1,583 dev recordings; output `speaker_similarity/speaker_similarity_all.csv`): for each recording, stock community-1 embedding of each speaker from clean per-channel reference speech (other speaker silent, 0.25 s margin; up to six 10 s windows), cosine similarity between the two speakers. Results (1,532 usable recordings):
- Spearman with fine-tuned confusion 0.56 (0.55 with baseline confusion, -0.32 with best-matched recall); the smaller speaker's share of speech has no relation (0.04). Within-speaker split-half similarity is stable (median 0.88, 0.85-0.90 per language); between-speaker median 0.42 (IQR 0.27-0.56).
- By similarity (recordings, mean confusion, collapse-like share): <0.3: 410, 3.0%, 5%; 0.3-0.4: 274, 4.7%, 5%; 0.4-0.5: 279, 6.6%, 11%; 0.5-0.6: 285, 10.2%, 27%; 0.6-0.7: 201, 17.0%, 57%; 0.7+: 64, 26.5%, 94%. The 17% of recordings above 0.6 hold 41% of the confusion; the 36% above 0.5 hold 64%.
- Language medians of between-speaker similarity range 0.32 (Babel_203, OP1_201, OP2_202) to 0.55 (BP_105) and correlate 0.76 with each language's mean confusion; the spread inside a language is larger than between languages, so it may reflect the speaker pairs (for example same-gender pairs) more than the language. Language and collection batch are not separable. Caveats: correlation, partly circular (the same embedding drives the clustering), measured on separate channels instead of the mix.

**Babel documentation and speakers** (`babel_docs.sbatch`, copies under `babel_docs/`): each corpus has `conversational` and `scripted` `reference_materials/demographics.tsv` (columns `outputFn, sessID, date, time, spkrCode, lineType, dialect, gen, envType, age, network, phoneModel, sampleCount, sampleRate`), a lexicon, a `LSP_*.pdf`, README files and an index page. The documentation does not define a speaker identity. `spkrCode` equals the session number in the file name and is identical for both lines of a call, so it is a session or participant code, not a per-person ID (OP1_102: 420 codes over 459 calls; 36 codes in more than one call, at most 3; repeated codes keep the same gender, age and dialect on each line). Distinct codes (conversational, matched to the RTTM recordings): training 7,861 calls and 7,418 codes in total over the 25 corpora (237-454 codes per corpus); dev 1,707 calls and 1,471 codes (51-60 per corpus, so dev speakers repeat across calls: for example OP3_401 has 186 dev calls on 60 codes, OP2_202 71 calls on 60 codes), while training is almost one call per code. Overlap of codes between training and dev: 0 in every corpus (zero shared codes), so the splits are speaker-disjoint by code. Limits: a person could hold different codes, so true distinct speakers cannot be counted; the repeated-code check was done on OP1_102 only.

## Files Changed / Created
- `run_babel_inference_and_finetune.py`: `--from-scratch` (reinitialises layers; the two SincNet filterbank tensors keep pretrained values and are logged), dataset `preload()`, `pin_memory`, persistent workers.
- `visualize_babel_diarization.py`: now plots inLine and outLine waveforms in separate panels on a shared amplitude scale plus reference and hypothesis RTTMs.
- New: `speaker_change_eval.py`, `bp101_vad_rttm_gen.sbatch`, `bp101_vadref_dev_finetune_eval.sbatch`, `bp101_vadref_scratch_dev_eval.sbatch`, `bp101_vadref_scratch_frac.sbatch`, `bp101_vadref_finetune_frac.sbatch`.
- New since Oct 23 (not yet committed; `.gitignore` now excludes the WAVs, `babel_docs/`, `transcripts_*/`, `inference*.txt` and the `#...#` autosave files): `perlang_finetune.sbatch`, `perlang_finetune_vad.sbatch`, `vad_rttm_gen_frac.sbatch`, `plot_babel_fbank_tsne.py` and `fbank_tsne.sbatch`, `plot_babel_feature_analysis.py` and `feature_analysis.sbatch`, `compare_vads.py` with `compare_vads.sbatch` and `compare_vads_all.sbatch`, `compare_vads_merged.py` with `vad_merged.sbatch`, `vad_compare_records.txt`, `analyze_confusion.py` with `confusion_analysis.sbatch`, `analyze_confusion_context.py` with `confusion_context.sbatch`, `plot_hyp_tracks.py` and `hyp_tracks.sbatch`, `plot_hyp_tracks_waveforms.py` and `hyp_tracks_waveforms.sbatch`, `make_mixed_audio.py` and `mixed_audio.sbatch`, `make_channel_audio.py` and `channel_audio.sbatch`, `rttm_to_textgrid.py`, `get_transcripts.sbatch`, `count_embedded_silence.py` and `embedded_silence.sbatch`, `speaker_similarity.py` and `speaker_similarity.sbatch`, `babel_docs.sbatch`, `download_mixed_audio.sftp`, plus small result files (`confusion_analysis/`, `confusion_context_*/`, `speaker_similarity/`, `textgrids/`, `embedded_silence_*.txt`).
- `make_babel_vad_rttm.py` (new): per-channel pyannote VAD at 16 kHz, subtracts transcript blocks that hold `<no-speech>` but no lexical text, writes a two-speaker RTTM (`<record>_inLine` / `<record>_outLine`). Latest fix: `load_pipeline` now calls `VoiceActivityDetection(...).instantiate({onset 0.8104, offset 0.4807, min_duration_on 0.0554, min_duration_off 0.0979})` using the official `pyannote/voice-activity-detection` config values.
- Earlier in the session (unchanged this stretch): `make_babel_merged_rttm.py`, `run_babel_inference_and_finetune.py`, `run_babel_inference_fraction.py` (+ backup), `visualize_babel_diarization.py`, `compare_babel_channel_levels.py`, `plot_babel_*.py`, and the sbatch scripts (`bp101_dev_finetune_eval.sbatch`, `next4_dev_finetune.sbatch`, `remaining20_dev_finetune.sbatch`, `diarize_all_*.sbatch`).

## Current Status
- Baseline and fine-tuned dev inference is done for all 25 corpora (10% of training). Summaries are in `diarize_all_dev_totals_collar0.tsv`, `diarize_all_dev_totals_collar025.tsv` and `dev_baseline_vs_finetuned_collar0.csv`.
- BP_101 baseline DER is about 58%, mostly Miss (about 57%). Likely cause: the transcript-based RTTM counts every timestamped interval containing words as speech, which overstates speech for BP_101. The outLine channel is also about 7 dB quieter than inLine in the recording examined.
- VAD RTTMs exist for all BP_101 dev and training recordings, and the batch-size and data-fraction sweeps for both fine-tuning and from-scratch training are complete (see Experiments). Best so far: fine-tuned on 100% of training at batch 16, DER 18.36% (Confusion 6.94%) vs 24.75% for the stock baseline.
- References are pseudo-labels, so DER values are estimates relative to the VAD output.
- All 25 corpora now have VAD references and per-language fine-tuned and baseline results against them (mean DER 27.94 to 21.82 over 24 languages). Remaining error is about 9% Miss and 8% Confusion, and Confusion is dominated by recordings where one speaker is absorbed by the other (collapse-like), not by overlap or segment context.
- Silero VAD agrees closely with pyannote VAD (F1 about 0.89); neither removes apparent channel crosstalk.
- Confusion is mostly collapse-like recordings, and the stock embedding's between-speaker similarity predicts them (Spearman 0.56; above 0.6 similarity, 57-94% of recordings collapse). Segmentation fine-tuning cannot fix this; it sits in the embedding and clustering stages.
- The transcripts embed `<no-speech>` tags inside text segments in most corpora (median 21% of text segments), so the original RTTMs overstate speech beyond BP_101; the VAD references handle these pauses only acoustically.
- Splits are speaker-disjoint by `spkrCode` in all 25 corpora, but a code is a session code, not a person ID.

## Next Steps
1. Decide on embedding work (user is thinking it over). The stock embedding is a small PyTorch ResNet34 (WeSpeaker) and can be fine-tuned, but the exact object and loading path in pyannote 4.0.7 are unchecked, and community-1 clustering is tied to the stock embedding space (PLDA, to be verified), so retrain PLDA or use cosine clustering with a tuned threshold. Cheaper first checks: tune the clustering threshold; set `num_speakers=2` (not set in any run so far). Measure success first with the similarity analysis (before/after), then DER.
2. Within-call contrastive objective for the fine-tune (positives: same speaker's windows; hardest negatives: the other speaker of the same call). Cross-call identity is not available in training (a code is a call-level code), though dev has repeated codes.
3. Language question: stock embedding was trained on other data (VoxCeleb-style wideband, mostly English); telephone domain mismatch is probably larger than language. Control: run the same similarity and confusion analysis on English telephone speech (Fisher) and CALLHOME German, both under `/projects/rps/map22/pichenylab/`. Decide the language split (training vs held-out test languages).
4. Pitch (F0) difference between the two speakers per call, to see whether same-gender-like pairs explain high similarity.
5. Reduce channel bleed in the VAD references (suppress speech on one channel when the other is much louder) and regenerate; compare against the current references. Check VAD coverage of transcript segments with vs without embedded `<no-speech>`.
6. Hand-check a few minutes of audio for a human-labelled sanity check of the references; repeat with more seeds, and optionally more epochs for the batch-16 fine-tunes (still improving at 100%).
7. Input features: normalise over speech frames only, consider an 8 kHz front end (about 40-64 mel bins up to 4 kHz).
8. Commit and push the new scripts and the notes (user does this). Check `git status` first; do not use a blanket add before confirming nothing large is untracked.

## Reminders
- Interactive container sessions are run by the user (`singbabelro` for read-only, `singbabel` for a writable overlay); the agent submits batch jobs with `sbatch`. Do not use a writable session while jobs hold the overlay read-only.
- The agent's login shell has no torch and cannot see `babel_mount`.
- The overlay is read-only in jobs. `silero-vad` and `webrtcvad-wheels` were installed on Oct 27 with a `singbabel` (read-write) session and are visible to batch jobs. `/home/map22` is read-only inside container jobs, so write outputs to the project directory and `cp` them after the container exits.
- Only about two GPU jobs per user run at once (`QOSMaxGRESPerUser`); GPU jobs with low utilisation may be cancelled after about 2 hours.
- The agent shell has no numpy or torch, so analysis that needs them runs as a CPU `sbatch` job inside the container; anything in pure Python can run directly.
- Check whether a file exists before writing into `/home/map22`: on Nov 1 three same-named files there (`BABEL_OP1_102_13450_20120421_200138.TextGrid`, `download_mixed_audio.sftp`, `download_102_textgrid.sftp`) were overwritten, and `/home/map22/NOTES_session.md` may also have existed before it was first written on Oct 15. Use new names and subfolders.
- Before any `git add`, list untracked files with sizes (`git ls-files --others --exclude-standard`): an earlier blanket add pulled in 2.3 GB of checkpoints.
