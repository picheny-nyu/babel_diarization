#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64GB
#SBATCH --time=23:59:00
#SBATCH --gres=gpu:1
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=diarize_all_training
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/diarize_all_training.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/diarize_all_training.err

singularity exec --nv --fakeroot --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
--mount type=bind,src=/projects/rps/map22/pichenylab/squash/babel.sqf,dst=/projects/rps/map22/pichenylab/squash/babel_mount,ro,image-src=/ \
    /share/apps/images/ubuntu-24.04.2.sif \
    /bin/bash -c "

source /ext3/env.sh

cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization
conda activate babel_diarization

time python3 /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/run_babel_inference_fraction.py \
  --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
  --rttm-root /projects/rps/map22/pichenylab/squash/babel_rttm \
  --split training \
  --fraction 1.0 \
  --merge-sample-rate 16000 \
  --model pyannote/speaker-diarization-community-1 \
  --run-label \"baseline (stock community-1)\" \
  --quiet-pooling-warning \
  --save-hyp-rttm-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_rttm_all_training \
  --save-ref-rttm-copy


"
