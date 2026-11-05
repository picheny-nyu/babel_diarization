#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=32GB
#SBATCH --time=00:45:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=compare_vads
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/compare_vads.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/compare_vads.err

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

    echo "===== import check under read-only overlay ====="
    python3 -c "import silero_vad, webrtcvad, torch; print(\"silero_vad ok, webrtcvad ok, torch\", torch.__version__)"

    echo "===== VAD comparison ====="
    python3 compare_vads.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --orig-rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
      --vad-rttm-root /projects/rps/map22/pichenylab/squash/babel_vad_rttm \
      --split dev \
      --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    chmod 644 vad_compare_*.png
  '

cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/vad_compare_*.png /home/map22/
