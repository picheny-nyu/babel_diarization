#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=8GB
#SBATCH --time=00:20:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=hyp_wave
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_tracks_waveforms.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_tracks_waveforms.err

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
    mkdir -p hyp_tracks_waveforms
    python3 plot_hyp_tracks_waveforms.py \
      --babel-root /projects/rps/map22/pichenylab/squash/babel_mount/babel \
      --project-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization \
      --confusion-csv confusion_analysis/confusion_per_recording.csv \
      --records IARPA_BABEL_OP1_102/BABEL_OP1_102_13450_20120421_200138 \
      --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_tracks_waveforms
    chmod 644 hyp_tracks_waveforms/*.png
  '

mkdir -p /home/map22/hyp_tracks_waveforms
cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_tracks_waveforms/*.png /home/map22/hyp_tracks_waveforms/
