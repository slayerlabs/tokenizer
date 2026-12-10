#!/usr/bin/env bash
# The Python of the GregA pipeline: pinned packages in a uv cache env, always isolated (`python -I`), because the
# scripts read downloaded data. Run from GregA/:  code/py.sh code/<script>.py ...   or   code/py.sh -m pytest code -q
exec uv run --no-project --python 3.12 \
  --with tokenizers==0.22.2 --with huggingface_hub==0.36.2 --with numpy==2.3.5 \
  --with nltk==3.9.2 --with pygments==2.19.2 --with pytest==8.4.2 --with gguf==0.17.1 --with jinja2==3.1.6 \
  --with pyarrow==21.0.0 --with zstandard==0.23.0 \
  python -I -B "$@"
