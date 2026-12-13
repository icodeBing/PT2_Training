#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    printf '%s\n' '用法：bash install_cuda128.sh' \
        '默认创建名为 pt2 的 Conda 环境。可用 AMP_PT2_CONDA_ENV 指定其他环境名。'
    exit 0
fi

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 1
}

[[ $# == 0 ]] || fail '请运行 bash install_cuda128.sh --help 查看用法。'
[[ $(uname -s) == Linux ]] || fail '请在有 NVIDIA GPU 的 Linux 服务器上运行。'

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
project_dir=$PWD
env_name=${AMP_PT2_CONDA_ENV:-pt2}
[[ $env_name =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ && $env_name != base && $env_name != root ]] \
    || fail '请为 AMP_PT2_CONDA_ENV 指定有效的独立 Conda 环境名。'

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader || true
fi

miniforge_dir="${XDG_DATA_HOME:-$HOME/.local/share}/amp-mjlab-pt2/miniforge3"
conda_bin=${CONDA_EXE:-}
if [[ ! -x $conda_bin ]]; then
    conda_bin=$(type -P conda || true)
fi
if [[ ! -x $conda_bin ]]; then
    for candidate in "$miniforge_dir" "$HOME/miniforge3" "$HOME/miniconda3" "/opt/conda"; do
        if [[ -x $candidate/bin/conda ]]; then
            conda_bin="$candidate/bin/conda"
            break
        fi
    done
fi
if [[ ! -x $conda_bin ]]; then
    printf '%s\n' '正在安装 Miniforge…'
    installer=$(mktemp)
    trap 'rm -f -- "$installer"' EXIT
    installer_url="https://github.com/conda-forge/miniforge/releases/download/26.9.4-2/Miniforge3-Linux-$(uname -m).sh"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 -o "$installer" "$installer_url"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$installer" "$installer_url"
    else
        fail '请先提供 curl、wget 或 Conda。'
    fi
    mkdir -p -- "$(dirname -- "$miniforge_dir")"
    bash "$installer" -b -u -p "$miniforge_dir"
    conda_bin="$miniforge_dir/bin/conda"
fi

printf '正在准备 Conda 环境 %s（Python 3.11）…\n' "$env_name"
conda_run=("$conda_bin" run --no-capture-output --name "$env_name")
conda_packages=(--yes --name "$env_name" --override-channels --channel conda-forge
    'python=3.11' pip git 'uv>=0.7')
if "${conda_run[@]}" true >/dev/null 2>&1; then
    "$conda_bin" install "${conda_packages[@]}"
else
    "$conda_bin" create --no-default-packages "${conda_packages[@]}"
fi
python=$("${conda_run[@]}" python -E -c 'import sys; print(sys.executable)')

printf '%s\n' '正在安装项目及 CUDA 12.8 依赖…'
UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}" \
"${conda_run[@]}" uv --no-config pip install --python "$python" --torch-backend cu128 \
    --editable "$project_dir" \
    'torch==2.10.0+cu128' \
    'torchvision==0.25.0+cu128' \
    'mujoco==3.8.1' \
    'mujoco-warp==3.9.0.1' \
    'warp-lang==1.14.0' \
    'tensordict==0.11.0' \
    'opencv-python-headless==4.13.0.92'
"${conda_run[@]}" uv --no-config pip check --python "$python"

printf '%s\n' '正在检查 PyTorch CUDA 和项目的 Warp 射线检测…'
"${conda_run[@]}" python -E - <<'PY'
import sys

import numpy as np
import torch
import torchvision

if torch.version.cuda != "12.8" or not torch.cuda.is_available():
    raise SystemExit("PyTorch 无法使用 CUDA 12.8。请检查 NVIDIA 驱动和 CUDA_VISIBLE_DEVICES。")

sys.path.insert(0, "scripts")
from _mjlab_compat import patch_warp_context_for_mjlab

patch_warp_context_for_mjlab()
from src.instinct_mj.utils.warp import convert_to_warp_mesh, raycast_mesh

device = "cuda:0"
points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
mesh = convert_to_warp_mesh(points, np.array([[0, 1, 2]], dtype=np.int32), device)
origin = torch.tensor([[[0.25, 0.25, 1.0]]], device=device)
direction = torch.tensor([[[0.0, 0.0, -1.0]]], device=device)
_, distance, _, _ = raycast_mesh(origin, direction, mesh, return_distance=True)
torch.testing.assert_close(distance, torch.ones((1, 1), device=device))
print(f"PyTorch {torch.__version__} / torchvision {torchvision.__version__} / {torch.cuda.get_device_name(0)}")
PY

"${conda_run[@]}" python -E scripts/list_envs.py

conda_base=$("$conda_bin" info --base)
printf '\n安装完成。激活环境：\n  source %q\n  conda activate %q\n' \
    "$conda_base/etc/profile.d/conda.sh" "$env_name"
