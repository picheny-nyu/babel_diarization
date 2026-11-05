#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 4
#SBATCH --mem=16GB
#SBATCH --time=01:30:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=confusion_context
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_context.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_context.err

set -euo pipefail

singularity exec --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    source /ext3/env.sh
    conda activate babel_diarization
    cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    for DELTA in 0.25 0.5; do
      echo "================ context window delta = ${DELTA} s ================"
      python3 analyze_confusion_context.py \
        --project-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization \
        --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_context_${DELTA} \
        --delta ${DELTA}
      chmod 644 confusion_context_${DELTA}/*
    done
  '

cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_context_0.25/context_confusion.png /home/map22/context_confusion_delta025.png
cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_context_0.5/context_confusion.png /home/map22/context_confusion_delta050.png
