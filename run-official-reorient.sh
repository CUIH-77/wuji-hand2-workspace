#!/usr/bin/env bash
set -euo pipefail
workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$workspace_dir/wuji-sim/.pixi/envs/mujoco/bin/python" "$workspace_dir/official_reorient.py" "$@"
