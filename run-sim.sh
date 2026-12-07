#!/usr/bin/env bash
set -euo pipefail

workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pixi_bin="$(command -v pixi || true)"
if [[ -z "$pixi_bin" ]]; then
    pixi_bin="$HOME/.local/bin/pixi"
fi
if [[ ! -x "$pixi_bin" ]]; then
    printf 'Pixi is missing. Install Pixi >= 0.84.1 first.\n' >&2
    exit 1
fi

sim_backend="${WUJI_SIM_BACKEND:-mujoco}"
case "$sim_backend" in
    mujoco) default_example=examples/mujoco/01_load_and_view.py ;;
    mujoco-warp) default_example=examples/mujoco_warp/01_load_and_step.py ;;
    *)
        printf 'WUJI_SIM_BACKEND must be mujoco or mujoco-warp.\n' >&2
        exit 2
        ;;
esac

gpu_render_ready=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    gpu_render_ready=1
fi

# Select Mesa while NVIDIA's graphics stack is mismatched. CUDA physics is independent.
# WUJI_SIM_SOFTWARE_RENDERING=1 forces Mesa; 0 keeps the system rendering defaults.
export MUJOCO_GL="${MUJOCO_GL:-egl}"
software_rendering="${WUJI_SIM_SOFTWARE_RENDERING:-auto}"
case "$software_rendering" in
    auto) software_rendering="$((1 - gpu_render_ready))" ;;
    0|1) ;;
    *)
        printf 'WUJI_SIM_SOFTWARE_RENDERING must be auto, 0, or 1.\n' >&2
        exit 2
        ;;
esac
if [[ "$software_rendering" == "1" ]]; then
    export LIBGL_ALWAYS_SOFTWARE=1
    export __GLX_VENDOR_LIBRARY_NAME=mesa
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
fi

cd "$workspace_dir/wuji-sim"
if [[ "$#" -eq 0 ]]; then
    set -- "$default_example" --hand right
fi
exec "$pixi_bin" run --locked -e "$sim_backend" python "$@"
