#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=32GB
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --account=torch_pr_1350_general

# Usage: sbatch --export=ALL,TAG=op1_102,CORPORA=IARPA_BABEL_OP1_102 -J <name> -o <out> -e <err> speaker_similarity.sbatch
# Leave CORPORA empty (TAG=all) to process every corpus.
set -euo pipefail

: "${TAG:?set TAG, e.g. all}"
export TAG CORPORA="${CORPORA:-}"

singularity exec --nv --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  --mount type=bind,src=/projects/rps/map22/pichenylab/squash/babel.sqf,dst=/projects/rps/map22/pichenylab/squash/babel_mount,ro,image-src=/ \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    source /ext3/env.sh
    conda activate babel_diarization
    cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    mkdir -p speaker_similarity
    python3 speaker_similarity.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --project-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization \
      --corpora "$CORPORA" \
      --out /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/speaker_similarity/speaker_similarity_${TAG}.csv
    chmod 644 speaker_similarity/*
  '
