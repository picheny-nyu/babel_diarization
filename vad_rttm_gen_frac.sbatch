#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64GB
#SBATCH --time=11:59:00
#SBATCH --gres=gpu:1
#SBATCH --account=torch_pr_1350_general

# Usage: sbatch --export=ALL,CORPUS=IARPA_BABEL_BP_104 -J <name> -o <out> -e <err> vad_rttm_gen_frac.sbatch
# Per-channel pyannote VAD minus transcript silence blocks, for dev and training of one corpus.
set -euo pipefail

: "${CORPUS:?set CORPUS, e.g. IARPA_BABEL_BP_104}"
export CORPUS

singularity exec --nv --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  --mount type=bind,src=/projects/rps/map22/pichenylab/squash/babel.sqf,dst=/projects/rps/map22/pichenylab/squash/babel_mount,ro,image-src=/ \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    source /ext3/env.sh
    conda activate babel_diarization
    cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization

    SCRIPT=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/make_babel_vad_rttm.py
    BABEL_ROOT=/projects/rps/map22/pichenylab/squash/babel_mount/babel
    OUT_ROOT=/projects/rps/map22/pichenylab/squash/babel_vad_rttm

    for SPLIT in dev training; do
      echo "===== VAD RTTMs: ${CORPUS} ${SPLIT}, all recordings ====="
      time python3 "$SCRIPT" \
        --babel-root "$BABEL_ROOT" \
        --out-root "$OUT_ROOT" \
        --corpora "$CORPUS" \
        --split "$SPLIT" \
        --sample-rate 16000
    done
  '
