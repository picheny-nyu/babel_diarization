#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 1
#SBATCH --mem=4GB
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_1350_general
#SBATCH --job-name=babel_docs
#SBATCH --output=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/babel_docs.out
#SBATCH --error=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/babel_docs.err

set -euo pipefail

singularity exec --fakeroot \
  --overlay /projects/rps/map22/pichenylab/pyannote-test/babel.ext3:ro \
  --mount type=bind,src=/projects/rps/map22/pichenylab/squash/babel.sqf,dst=/projects/rps/map22/pichenylab/squash/babel_mount,ro,image-src=/ \
  /share/apps/images/ubuntu-24.04.2.sif \
  /bin/bash -lc '
    set -euo pipefail
    ROOT=/projects/rps/map22/pichenylab/squash/babel_mount/babel
    OUT=/projects/rps/map22/pichenylab/pyannote-test/babel_diarization/babel_docs
    mkdir -p "$OUT"
    : > "$OUT/listing.txt"
    for c in "$ROOT"/*/; do
      name=$(basename "$c")
      echo "== $name" >> "$OUT/listing.txt"
      find "$c" -maxdepth 4 -type f ! -name "*.sph" ! -name "*.wav" ! -path "*/audio/*" ! -path "*/transcript*" -printf "%s\t%P\n" >> "$OUT/listing.txt"
      mkdir -p "$OUT/$name"
      find "$c" -maxdepth 4 -type f ! -name "*.sph" ! -name "*.wav" ! -path "*/audio/*" ! -path "*/transcript*" -size -3M -print0 \
        | while IFS= read -r -d "" f; do
            rel=${f#"$c"}
            mkdir -p "$OUT/$name/$(dirname "$rel")"
            cp "$f" "$OUT/$name/$rel"
          done
    done
    chmod -R a+rX "$OUT"
    echo "files copied: $(find "$OUT" -type f | wc -l)"
    du -sh "$OUT"
  '
