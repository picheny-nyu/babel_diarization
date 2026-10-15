#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64GB
#SBATCH --time=11:59:00
#SBATCH --gres=gpu:1
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=next4_finetune
#SBATCH --array=0-3
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/next4_dev_finetune_%A_%a.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/next4_dev_finetune_%A_%a.err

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
    RTTM_ROOT=/projects/rps/map22/pichenylab/squash/babel_rttm
    BASE_PIPELINE=pyannote/speaker-diarization-community-1
    CORPORA=(IARPA_BABEL_BP_104 IARPA_BABEL_BP_105 IARPA_BABEL_BP_106 IARPA_BABEL_BP_107)
    CORPUS=${CORPORA[$SLURM_ARRAY_TASK_ID]}
    CHECKPOINT_DIR=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/${CORPUS}_finetune_10pct

    echo "===== Baseline inference: ${CORPUS} dev, all recordings ====="
    time python3 "$SCRIPT" \
      --mode infer \
      --babel-root "$BABEL_ROOT" \
      --rttm-root "$RTTM_ROOT" \
      --corpora "$CORPUS" \
      --split dev \
      --inference-fraction 1.0 \
      --merge-sample-rate 16000 \
      --model "$BASE_PIPELINE" \
      --run-label "baseline stock community-1" \
      --quiet-pooling-warning \
      --save-hyp-rttm-dir "/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/${CORPUS}_baseline_dev_hyp_rttm" \
      --save-ref-rttm-copy

    echo "===== Fine-tuning: ${CORPUS} training, 10 percent ====="
    time python3 "$SCRIPT" \
      --mode finetune \
      --babel-root "$BABEL_ROOT" \
      --rttm-root "$RTTM_ROOT" \
      --corpora "$CORPUS" \
      --split training \
      --finetune-fraction 0.10 \
      --seed 42 \
      --merge-sample-rate 16000 \
      --base-pipeline "$BASE_PIPELINE" \
      --epochs 5 \
      --lr 1e-4 \
      --output-dir "$CHECKPOINT_DIR"

    echo "===== Fine-tuned inference: ${CORPUS} dev, all recordings ====="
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
      --run-label "fine-tuned community-1 segmentation" \
      --quiet-pooling-warning \
      --save-hyp-rttm-dir "/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/${CORPUS}_finetuned_dev_hyp_rttm" \
      --save-ref-rttm-copy
  '
