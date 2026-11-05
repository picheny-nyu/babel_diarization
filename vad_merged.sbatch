#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=vad_merged
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/vad_merged.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/vad_merged.err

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
    mkdir -p vad_merged

    python3 compare_vads_merged.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --orig-rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
      --vad-rttm-root /projects/rps/map22/pichenylab/squash/babel_vad_rttm \
      --split dev \
      --records IARPA_BABEL_BP_101/BABEL_BP_101_76192_20111102_164411 \
                IARPA_BABEL_BP_101/BABEL_BP_101_95120_20111120_194049 \
                IARPA_BABEL_BP_106/BABEL_BP_106_61385_20120227_200049 \
                $(cat vad_compare_records.txt) \
      --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/vad_merged
    chmod 644 vad_merged/*.png
  '

mkdir -p /home/map22/vad_merged
cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/vad_merged/*.png /home/map22/vad_merged/
