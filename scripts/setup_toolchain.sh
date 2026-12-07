set -euo pipefail

site_packages="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
source_root="${site_packages}/nvidia/cu13"
target="${1:-${VIRTUAL_ENV:?activate the project environment first}/cuda}"

if ! command -v "${CXX:-c++}" >/dev/null; then
  echo "a C++ compiler is required: install g++ or set CC and CXX" >&2
  exit 1
fi
[ -x "${source_root}/bin/nvcc" ] || { echo "nvcc not found: install the paged extra" >&2; exit 1; }

driver=""
for candidate in /usr/lib/wsl/lib/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1; do
  if [ -e "${candidate}" ]; then
    driver="${candidate}"
    break
  fi
done
[ -n "${driver}" ] || { echo "libcuda.so.1 not found: install the NVIDIA driver" >&2; exit 1; }

mkdir -p "${target}/lib64"
for directory in bin include nvvm; do
  ln -sfn "${source_root}/${directory}" "${target}/${directory}"
done
ln -sfn "${source_root}/lib/libcudart.so.13" "${target}/lib64/libcudart.so"
ln -sfn "${driver}" "${target}/lib64/libcuda.so"
echo "export CUDA_HOME=${target}"
