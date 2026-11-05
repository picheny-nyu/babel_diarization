#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 4
#SBATCH --mem=16GB
#SBATCH --time=01:00:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=confusion_analysis
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_analysis.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_analysis.err

set -euo pipefail

singularity exec --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    source /ext3/env.sh
    conda activate babel_diarization
    cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    python3 analyze_confusion.py \
      --project-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization \
      --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_analysis
    chmod 644 confusion_analysis/*
  '

cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/confusion_analysis/confusion_analysis.png /home/map22/confusion_analysis.png
