#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=96GB
#SBATCH --time=11:59:00
#SBATCH --gres=gpu:1
#SBATCH --account=torch_pr_1350_general

# Per-language baseline, fine-tune on all training data, fine-tuned inference on all dev data; VAD-derived references.
# Usage: sbatch --export=ALL,CORPUS=IARPA_BABEL_BP_104 -J <name> -o <out> -e <err> perlang_finetune_vad.sbatch
set -euo pipefail

: "${CORPUS:?set CORPUS, e.g. IARPA_BABEL_BP_104}"
export CORPUS EPOCHS="${EPOCHS:-5}" LR="${LR:-1e-4}" BATCH="${BATCH:-16}" WORKERS="${WORKERS:-8}"

singularity exec --nv --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  --mount type=bind,src=/projects/rps/map22/pichenylab/squash/babel.sqf,dst=/projects/rps/map22/pichenylab/squash/babel_mount,ro,image-src=/ \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    source /ext3/env.sh
    conda activate babel_diarization
    cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization

    SCRIPT=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/run_babel_inference_and_finetune.py
    BABEL_ROOT=/projects/rps/map22/pichenylab/squash/babel_mount/babel
    RTTM_ROOT=/projects/rps/map22/pichenylab/squash/babel_vad_rttm
    BASE_PIPELINE=pyannote/speaker-diarization-community-1
    OUT=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    CHECKPOINT_DIR=$OUT/${CORPUS}_vadref_perlang_finetune_all

    echo "===== Baseline inference vs VAD reference: ${CORPUS} dev ====="
    time python3 "$SCRIPT" \
      --mode infer \
      --babel-root "$BABEL_ROOT" \
      --rttm-root "$RTTM_ROOT" \
      --corpora "$CORPUS" \
      --split dev \
      --inference-fraction 1.0 \
      --merge-sample-rate 16000 \
      --model "$BASE_PIPELINE" \
      --run-label "baseline stock community-1 (VAD ref) ${CORPUS}" \
      --quiet-pooling-warning \
      --save-hyp-rttm-dir $OUT/${CORPUS}_vadref_baseline_dev_hyp_rttm \
      --save-ref-rttm-copy

    echo "===== Fine-tuning vs VAD reference: ${CORPUS} all training data, ${EPOCHS} epochs, lr ${LR}, batch ${BATCH} ====="
    time python3 "$SCRIPT" \
      --mode finetune \
      --babel-root "$BABEL_ROOT" \
      --rttm-root "$RTTM_ROOT" \
      --corpora "$CORPUS" \
      --split training \
      --finetune-fraction 1.0 \
      --seed 42 \
      --merge-sample-rate 16000 \
      --base-pipeline "$BASE_PIPELINE" \
      --epochs "$EPOCHS" \
      --lr "$LR" \
      --batch-size "$BATCH" \
      --num-workers "$WORKERS" \
      --output-dir "$CHECKPOINT_DIR"

    echo "===== Fine-tuned inference vs VAD reference: ${CORPUS} all dev data ====="
    time python3 "$SCRIPT" \
      --mode infer \
      --babel-root "$BABEL_ROOT" \
      --rttm-root "$RTTM_ROOT" \
      --corpora "$CORPUS" \
      --split dev \
      --inference-fraction 1.0 \
      --merge-sample-rate 16000 \
      --model "$BASE_PIPELINE" \
      --finetuned-segmentation-checkpoint "$CHECKPOINT_DIR/final" \
      --run-label "per-language fine-tuned (VAD ref) ${CORPUS}" \
      --quiet-pooling-warning \
      --save-hyp-rttm-dir $OUT/${CORPUS}_vadref_perlang_finetuned_dev_hyp_rttm \
      --save-ref-rttm-copy
  '
