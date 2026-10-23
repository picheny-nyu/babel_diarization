#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=96GB
#SBATCH --time=11:59:00
#SBATCH --gres=gpu:1
#SBATCH --account=torch_pr_1350_general

# Usage: sbatch --export=ALL,FRACTION=0.2,TAG=20pct[,BATCH=16,WORKERS=8] -J bp101_scr20 -o <out> -e <err> bp101_vadref_scratch_frac.sbatch
set -euo pipefail

: "${FRACTION:?set FRACTION, e.g. 0.2}"
: "${TAG:?set TAG, e.g. 20pct}"
export FRACTION TAG EPOCHS="${EPOCHS:-30}" LR="${LR:-1e-3}" BATCH="${BATCH:-4}" WORKERS="${WORKERS:-2}"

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
    RTTM_ROOT=/projects/rps/map22/pichenylab/squash/babel_vad_rttm_bp101
    CORPUS=IARPA_BABEL_BP_101
    BASE_PIPELINE=pyannote/speaker-diarization-community-1
    OUT=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    CHECKPOINT_DIR=$OUT/bp101_vadref_scratch_${TAG}

    echo "===== From-scratch training: ${CORPUS} training, fraction ${FRACTION}, ${EPOCHS} epochs, lr ${LR} ====="
    time python3 "$SCRIPT" \
      --mode finetune \
      --from-scratch \
      --babel-root "$BABEL_ROOT" \
      --rttm-root "$RTTM_ROOT" \
      --corpora "$CORPUS" \
      --split training \
      --finetune-fraction "$FRACTION" \
      --seed 42 \
      --merge-sample-rate 16000 \
      --base-pipeline "$BASE_PIPELINE" \
      --epochs "$EPOCHS" \
      --lr "$LR" \
      --batch-size "$BATCH" \
      --num-workers "$WORKERS" \
      --output-dir "$CHECKPOINT_DIR"

    echo "===== From-scratch (${TAG}) inference vs VAD reference: ${CORPUS} dev ====="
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
      --run-label "from-scratch ${TAG} (VAD ref)" \
      --quiet-pooling-warning \
      --save-hyp-rttm-dir $OUT/bp101_vadref_scratch_${TAG}_dev_hyp_rttm \
      --save-ref-rttm-copy
  '
