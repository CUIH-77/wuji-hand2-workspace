#!/usr/bin/env bash
set -euo pipefail
workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
control_python="$workspace_dir/.venv-control/bin/python"
if [[ ! -x "$control_python" ]]; then
    printf 'Install the control environment first; see requirements-control.txt and README.md.\n' >&2
    exit 1
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    export LIBGL_ALWAYS_SOFTWARE=1
    export __GLX_VENDOR_LIBRARY_NAME=mesa
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
fi
cd "$workspace_dir"
exec "$control_python" -u -m hand_control.app "$@"
