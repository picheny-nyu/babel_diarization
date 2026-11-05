#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 4
#SBATCH --mem=16GB
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=fbank_tsne
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/fbank_tsne.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/fbank_tsne.err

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
    python3 plot_babel_fbank_tsne.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
      --split dev \
      --corpus IARPA_BABEL_BP_106 \
      --record-id BABEL_BP_106_61385_20120227_200049 \
      --output /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/fbank_tsne.png
    chmod 644 /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/fbank_tsne.png
  '

cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/fbank_tsne.png /home/map22/fbank_tsne.png
