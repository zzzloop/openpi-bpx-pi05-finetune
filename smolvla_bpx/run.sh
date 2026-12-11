#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(dirname -- "$here")"
python="$here/.venv/bin/python"
if [[ ! -x "$python" ]]; then
  echo "先在联网时执行 bash smolvla_bpx/setup_once.sh（只安装 SmolVLA 环境）。" >&2
  exit 1
fi
export PYTHONPATH="$repo:$repo/src:$repo/packages/openpi-client/src"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONHOME
if [[ ${1:-} == console ]]; then
  shift
  exec "$python" -m smolvla_bpx.console "$@"
fi
exec "$python" -m smolvla_bpx.cli "$@"
