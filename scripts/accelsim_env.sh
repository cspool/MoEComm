#!/usr/bin/env bash
# Source this file to activate the project-local Accel-Sim toolchain.

MOECOMM_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
export MOECOMM_PROJECT_DIR="$(cd -- "${MOECOMM_SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
export MOECOMM_ENV_DIR="${MOECOMM_ENV_DIR:-${MOECOMM_PROJECT_DIR}/.env}"
export CUDA_INSTALL_PATH="${CUDA_INSTALL_PATH:-${MOECOMM_ENV_DIR}/cuda-12.8}"
export MOECOMM_CMAKE_ROOT="${MOECOMM_CMAKE_ROOT:-${MOECOMM_ENV_DIR}/cmake-3.28.6-linux-x86_64}"

if [ ! -x "${CUDA_INSTALL_PATH}/bin/nvcc" ]; then
  echo "Missing project CUDA toolkit: ${CUDA_INSTALL_PATH}" >&2
  echo "Run: bash ${MOECOMM_PROJECT_DIR}/scripts/setup_accelsim_env.sh" >&2
  return 1 2>/dev/null || exit 1
fi
if [ ! -x "${MOECOMM_CMAKE_ROOT}/bin/cmake" ]; then
  echo "Missing project CMake: ${MOECOMM_CMAKE_ROOT}" >&2
  echo "Run: bash ${MOECOMM_PROJECT_DIR}/scripts/setup_accelsim_env.sh" >&2
  return 1 2>/dev/null || exit 1
fi

export PATH="${MOECOMM_CMAKE_ROOT}/bin:${CUDA_INSTALL_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_INSTALL_PATH}/lib64:${LD_LIBRARY_PATH:-}"
