set -euo pipefail

bash scripts/setup_toolchain.sh /cache/cuda >/dev/null
export CUDA_HOME=/cache/cuda
exec python -m minivllm "$@"
