#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=16GB
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=mixed_audio
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/mixed_audio.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/mixed_audio.err

set -euo pipefail

singularity exec --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  --mount type=bind,src=/projects/rps/map22/pichenylab/squash/babel.sqf,dst=/projects/rps/map22/pichenylab/squash/babel_mount,ro,image-src=/ \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    source /ext3/env.sh
    conda activate babel_diarization
    cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization

    python3 make_mixed_audio.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --split dev \
      --records IARPA_BABEL_BP_101/BABEL_BP_101_76192_20111102_164411 \
                IARPA_BABEL_BP_101/BABEL_BP_101_95120_20111120_194049 \
                IARPA_BABEL_BP_106/BABEL_BP_106_61385_20120227_200049 \
                $(cat vad_compare_records.txt) \
      --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/mixed_audio
    chmod 644 mixed_audio/*
  '
