#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=8GB
#SBATCH --time=00:45:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=embedded_silence
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/embedded_silence.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/embedded_silence.err

set -euo pipefail

singularity exec --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  --mount type=bind,src=/projects/rps/map22/pichenylab/squash/babel.sqf,dst=/projects/rps/map22/pichenylab/squash/babel_mount,ro,image-src=/ \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    python3 count_embedded_silence.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --branches conversational \
      --out /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/embedded_silence_conversational.txt
  '
