#!/usr/bin/env bash
# Online, one-time installation; no changes to the OpenPI training environment.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
uv venv --allow-existing --python 3.11 "$here/.venv"
uv pip install --python "$here/.venv/bin/python" -r "$here/requirements.txt"
exec env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE -u TRANSFORMERS_OFFLINE bash "$here/run.sh" "$@" fetch
