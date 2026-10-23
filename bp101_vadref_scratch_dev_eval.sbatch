#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64GB
#SBATCH --time=11:59:00
#SBATCH --gres=gpu:1
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=bp101_scratch_eval
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/bp101_vadref_scratch_dev_eval.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/bp101_vadref_scratch_dev_eval.err

set -euo pipefail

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
    CHECKPOINT_DIR=$OUT/bp101_vadref_scratch_10pct

    # Same 10 percent subset and seed as the fine-tuning run; more epochs and a higher lr for random init.
    echo "===== Training segmentation from scratch on VAD reference: ${CORPUS} training, 10 percent ====="
    time python3 "$SCRIPT" \
      --mode finetune \
      --from-scratch \
      --babel-root "$BABEL_ROOT" \
      --rttm-root "$RTTM_ROOT" \
      --corpora "$CORPUS" \
      --split training \
      --finetune-fraction 0.10 \
      --seed 42 \
      --merge-sample-rate 16000 \
      --base-pipeline "$BASE_PIPELINE" \
      --epochs 30 \
      --lr 1e-3 \
      --output-dir "$CHECKPOINT_DIR"

    echo "===== From-scratch segmentation inference vs VAD reference: ${CORPUS} dev ====="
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
      --run-label "from-scratch segmentation (VAD ref)" \
      --quiet-pooling-warning \
      --save-hyp-rttm-dir $OUT/bp101_vadref_scratch_dev_hyp_rttm \
      --save-ref-rttm-copy
  '
