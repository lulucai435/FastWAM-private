#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility,graphics}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FW_HOME="${FW_HOME:-$HOME/fastwam-v2}"
[[ "$FW_HOME" = /* ]] || { echo "FW_HOME must be an absolute path"; exit 2; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
envdir="$FW_HOME/venv"
py="$envdir/bin/python"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$FW_HOME/uv-cache}"
export UV_PYTHON_INSTALL_DIR="$FW_HOME/python"
export UV_LINK_MODE=copy
data="$FW_HOME/inputs"
action="${1:-help}"
if (( $# )); then shift; fi
install_env() {
  [[ "$(uname -sm)" == "Linux x86_64" ]] || { echo 'Use x86_64 Linux'; exit 2; }
  mkdir -p "$FW_HOME"
  for cmd in git curl cat g++ make; do command -v "$cmd" >/dev/null || { echo "Missing $cmd. See README.md"; exit 2; }; done
  if command -v uv >/dev/null; then uvbin="$(command -v uv)"
  else
    if [[ ! -x "$FW_HOME/bootstrap/bin/uv" ]]; then
      python3 -m venv "$FW_HOME/bootstrap"
      "$FW_HOME/bootstrap/bin/python" -m pip install uv==0.9.4
    fi
    uvbin="$FW_HOME/bootstrap/bin/uv"
  fi
  if [[ ! -x "$py" ]]; then "$uvbin" venv --python 3.10.19 --python-preference only-managed "$envdir"; fi
  "$py" -c 'import sys,tarfile; assert sys.version_info[:2]==(3,10) and hasattr(tarfile,"data_filter")'
  "$uvbin" pip install --python "$py" --link-mode copy -r requirements.lock
  "$uvbin" pip check --python "$py"
  "$py" patch_env.py
  if [[ ! -e "$FW_HOME/curobo" ]]; then
    git clone --depth 1 --branch v0.7.8 https://github.com/NVlabs/curobo.git "$FW_HOME/curobo"
  fi
  [[ "$(git -C "$FW_HOME/curobo" rev-parse HEAD)" == d64c4b005459db10c5dd867d8b30a87d5bda9bdb ]] || { echo "Wrong cuRobo revision"; exit 1; }
  "$py" ../../audit_runs/skill_budget_v2_20261217/test_windows.py
}
fetch() {
  local python="$py"
  [[ -x "$python" ]] || python=python3
  "$python" fetch.py --root "$data" "$@"
}
read_dataset() { "$py" check_dataset.py "$data/extracted_dataset/robotwin2.0"; }
case "$action" in
  plan) fetch --plan release models simulator dataset ;;
  env) install_env ;;
  all|eval)
    install_env
    fetch release models simulator
    "$py" portable.py prepare
    if [[ "$action" == all ]]; then fetch dataset; read_dataset; fi ;;
  models) fetch release models ;;
  simulator) fetch simulator ;;
  dataset) fetch dataset ;;
  check-data) read_dataset ;;
  dit) fetch dit ;;
  verify) fetch --verify release models simulator dataset ;;
  prepare|check|smoke|run|report) "$py" portable.py "$action" "$@" ;;
  help|--help|-h) echo "bash setup.sh {plan|all|eval|env|models|simulator|dataset|dit|verify|check-data|prepare|check|smoke [task]|run|report}" ;;
  *) echo "Unknown command $action" >&2; exit 2 ;;
esac
