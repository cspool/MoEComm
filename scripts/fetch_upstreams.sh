#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
DESTINATION="${1:-${PROJECT_DIR}/third_party}"

ACCEL_REPO="https://github.com/accel-sim/accel-sim-framework.git"
ACCEL_COMMIT="d930ad6d02c09bb56867132583735aba0389cff4"
BOOKSIM_REPO="https://github.com/booksim/booksim2.git"
BOOKSIM_COMMIT="28f43299f1706a3160ffac721ca461d74eb6e618"

fetch_one() {
  local repository="$1"
  local commit="$2"
  local directory="$3"
  if [ ! -d "${directory}/.git" ]; then
    # Use a regular clone. Some Git servers implement partial-clone lazy blob
    # checkout as a long-running background fetch, which makes reproducibility
    # scripts appear to finish before the worktree is populated.
    git clone --no-checkout "${repository}" "${directory}"
  fi
  git -C "${directory}" fetch --depth 1 origin "${commit}"
  git -C "${directory}" checkout --detach "${commit}"
  test "$(git -C "${directory}" rev-parse HEAD)" = "${commit}"
}

mkdir -p "${DESTINATION}"
fetch_one "${ACCEL_REPO}" "${ACCEL_COMMIT}" "${DESTINATION}/accel-sim-framework"
fetch_one "${BOOKSIM_REPO}" "${BOOKSIM_COMMIT}" "${DESTINATION}/booksim2"

echo "Pinned upstream sources are available under ${DESTINATION}."
