#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=hyp_tracks
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_tracks.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_tracks.err

set -euo pipefail

singularity exec --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    source /ext3/env.sh
    conda activate babel_diarization
    cd /projects/rps/map22/pichenylab/pyannote-test/babel_diarization
    mkdir -p hyp_tracks

    python3 plot_hyp_tracks.py \
      --project-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization \
      --confusion-csv confusion_analysis/confusion_per_recording.csv \
      --records IARPA_BABEL_BP_101/BABEL_BP_101_76192_20111102_164411 \
                IARPA_BABEL_BP_101/BABEL_BP_101_95120_20111120_194049 \
                IARPA_BABEL_BP_106/BABEL_BP_106_61385_20120227_200049 \
                $(cat vad_compare_records.txt) \
      --out-dir /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_tracks
    chmod 644 hyp_tracks/*.png
  '

mkdir -p /home/map22/hyp_tracks
cp /projects/rps/map22/pichenylab/pyannote-test/babel_diarization/hyp_tracks/*.png /home/map22/hyp_tracks/
