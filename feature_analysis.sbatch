#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 4
#SBATCH --mem=24GB
#SBATCH --time=01:00:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=feature_analysis
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/feature_analysis.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/feature_analysis.err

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
    python3 plot_babel_feature_analysis.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
      --split dev \
      --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    chmod 644 feature_raw_spectrum.png feature_segment_tsne.png
  '

cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/feature_raw_spectrum.png /home/map22/feature_raw_spectrum.png
cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/feature_segment_tsne.png /home/map22/feature_segment_tsne.png
