#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=8GB
#SBATCH --time=00:20:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=channel_audio
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/channel_audio.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/channel_audio.err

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
    python3 make_channel_audio.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --split dev \
      --records IARPA_BABEL_OP1_102/BABEL_OP1_102_13450_20120421_200138 \
      --mixed-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/mixed_audio \
      --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/channel_audio
    chmod 644 channel_audio/*
  '
