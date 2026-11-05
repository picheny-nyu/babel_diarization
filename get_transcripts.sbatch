#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 1
#SBATCH --mem=2GB
#SBATCH --time=00:10:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=get_transcripts
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/get_transcripts.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/get_transcripts.err

set -euo pipefail

singularity exec --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  --mount type=bind,src=/projects/rps/map22/pichenylab/squash/babel.sqf,dst=/projects/rps/map22/pichenylab/squash/babel_mount,ro,image-src=/ \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    OUT=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/transcripts_op1_102
    mkdir -p "$OUT"
    find /projects/rps/map22/pichenylab/squash/babel_mount/babel/IARPA_BABEL_OP1_102 -path "*dev*" -name "BABEL_OP1_102_13450_20120421_200138_*" -not -name "*.sph" -not -name "*.wav" -print | tee "$OUT/found.txt"
    while read -r f; do
      d=$(basename "$(dirname "$f")")
      cp "$f" "$OUT/${d}__$(basename "$f")"
    done < "$OUT/found.txt"
    chmod 644 "$OUT"/*
    ls -la "$OUT"
  '
