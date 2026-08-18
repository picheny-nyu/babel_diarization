# babel_diarization

For experiments in capstone project on multilingual diarization using the babel data.

## Pyannote build with native SPH support

This repository now includes a Python 3.12 build configuration for `pyannote.audio`
that can read SPH (NIST Sphere) audio directly, so the original BABEL `.sph` files
do not need to be recopied or converted.

### Build

```bash
docker build -t babel-diarization:py312-sph .
```

### Verify SPH support in the built image

```bash
docker run --rm babel-diarization:py312-sph python -c "import soundfile as sf; formats = sf.available_formats(); print(formats); assert 'NIST' in formats"
```

The command should print the available format map and exit successfully.
