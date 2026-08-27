#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
ENV_DIR="${MOECOMM_ENV_DIR:-${PROJECT_DIR}/.env}"
DOWNLOAD_DIR="${ENV_DIR}/downloads"
CUDA_ROOT="${ENV_DIR}/cuda-12.8"
CMAKE_ROOT="${ENV_DIR}/cmake-3.28.6-linux-x86_64"
ACCEL_DIR="${PROJECT_DIR}/third_party/accel-sim-framework"
GPGPU_DIR="${ACCEL_DIR}/gpu-simulator/gpgpu-sim"
PYBIND_DIR="${ACCEL_DIR}/gpu-simulator/extern/pybind11"

CUDA_INSTALLER="cuda_12.8.1_570.124.06_linux.run"
CUDA_URL="https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/${CUDA_INSTALLER}"
CUDA_SHA256="228f6bcaf5b7618d032939f431914fc92d0e5ed39ebe37098a24502f26a19797"
CMAKE_ARCHIVE="cmake-3.28.6-linux-x86_64.tar.gz"
CMAKE_URL="https://github.com/Kitware/CMake/releases/download/v3.28.6/${CMAKE_ARCHIVE}"
CMAKE_SHA256="931e3c0d546ee03ca72bb147ccd9b49e3b6252f765f66bf21b9d165519940458"
GPGPU_REPO="https://github.com/accel-sim/gpgpu-sim_distribution.git"
GPGPU_COMMIT="213ab6630e4e33375f064c8be4cad0382d923582"
PYBIND_REPO="https://github.com/pybind/pybind11.git"
PYBIND_TAG="v2.10.4"

if [ -f "${ENV_DIR}/manifest.json" ] && \
   [ -x "${CUDA_ROOT}/bin/nvcc" ] && \
   [ -x "${CMAKE_ROOT}/bin/cmake" ] && \
   [ -d "${GPGPU_DIR}/.git" ] && \
   [ "$(git -C "${GPGPU_DIR}" rev-parse HEAD)" = "${GPGPU_COMMIT}" ] && \
   [ -d "${PYBIND_DIR}/.git" ]; then
  mkdir -p "${PROJECT_DIR}/results"
  cp "${ENV_DIR}/manifest.json" "${PROJECT_DIR}/results/environment.json"
  cat "${ENV_DIR}/manifest.json"
  exit 0
fi

mkdir -p "${DOWNLOAD_DIR}" "${ENV_DIR}"

if command -v apt-get >/dev/null 2>&1; then
  if [ "$(id -u)" -ne 0 ]; then
    echo "System build dependencies require root. Re-run with sudo." >&2
    exit 2
  fi
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  if ! apt-get install -y --no-install-recommends \
      wget curl ca-certificates build-essential xutils-dev bison flex \
      zlib1g-dev libglu1-mesa-dev git g++ libssl-dev libxml2-dev \
      libzstd-dev python3-dev python3-setuptools python3-pip pkg-config; then
    # Some research images mix Ubuntu Mesa headers with Debian's GLVND
    # development packages. Finish that otherwise compatible transaction in a
    # deterministic noninteractive mode instead of leaving dpkg half-set-up.
    DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC \
      apt-get -o Dpkg::Options::="--force-overwrite" -f install -y
    DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC dpkg --configure -a
  fi
  test -z "$(dpkg --audit)"
fi

if [ ! -x "${CMAKE_ROOT}/bin/cmake" ]; then
  if [ ! -f "${DOWNLOAD_DIR}/${CMAKE_ARCHIVE}" ]; then
    curl -fL --retry 5 --retry-delay 2 \
      "${CMAKE_URL}" -o "${DOWNLOAD_DIR}/${CMAKE_ARCHIVE}"
  fi
  echo "${CMAKE_SHA256}  ${DOWNLOAD_DIR}/${CMAKE_ARCHIVE}" | sha256sum -c -
  tar -xzf "${DOWNLOAD_DIR}/${CMAKE_ARCHIVE}" -C "${ENV_DIR}"
fi

if [ ! -x "${CUDA_ROOT}/bin/nvcc" ]; then
  if [ ! -f "${DOWNLOAD_DIR}/${CUDA_INSTALLER}" ]; then
    curl -fL --retry 5 --retry-delay 5 \
      "${CUDA_URL}" -o "${DOWNLOAD_DIR}/${CUDA_INSTALLER}"
  fi
  echo "${CUDA_SHA256}  ${DOWNLOAD_DIR}/${CUDA_INSTALLER}" | sha256sum -c -
  sh "${DOWNLOAD_DIR}/${CUDA_INSTALLER}" --silent --toolkit \
    --toolkitpath="${CUDA_ROOT}" --defaultroot="${CUDA_ROOT}"
fi

if [ ! -d "${GPGPU_DIR}/.git" ]; then
  git clone "${GPGPU_REPO}" "${GPGPU_DIR}"
fi
git -C "${GPGPU_DIR}" fetch --depth 1 origin "${GPGPU_COMMIT}"
git -C "${GPGPU_DIR}" checkout --detach "${GPGPU_COMMIT}"

if [ ! -d "${PYBIND_DIR}/.git" ]; then
  git clone --depth 1 --branch "${PYBIND_TAG}" \
    "${PYBIND_REPO}" "${PYBIND_DIR}"
fi
git -C "${PYBIND_DIR}" checkout --detach "${PYBIND_TAG}"

source "${SCRIPT_DIR}/accelsim_env.sh"

cat > "${ENV_DIR}/manifest.json" <<EOF
{
  "cuda_root": "${CUDA_ROOT}",
  "cuda_version": "$(nvcc --version | awk '/release/ {gsub(/,/, "", $5); print $5}')",
  "cmake_root": "${CMAKE_ROOT}",
  "cmake_version": "$(cmake --version | awk 'NR==1 {print $3}')",
  "python_version": "$(python3 --version | awk '{print $2}')",
  "gcc_version": "$(gcc -dumpfullversion)",
  "nvidia_driver_version": "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)",
  "cuda_installer_sha256": "${CUDA_SHA256}",
  "cmake_archive_sha256": "${CMAKE_SHA256}",
  "gpgpu_sim_commit": "$(git -C "${GPGPU_DIR}" rev-parse HEAD)",
  "pybind11_commit": "$(git -C "${PYBIND_DIR}" rev-parse HEAD)",
  "marker": "MOECOMM_AUTO_CONFIGURED_ENVIRONMENT"
}
EOF

mkdir -p "${PROJECT_DIR}/results"
cp "${ENV_DIR}/manifest.json" "${PROJECT_DIR}/results/environment.json"
cat "${ENV_DIR}/manifest.json"
