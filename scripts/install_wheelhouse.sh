#!/usr/bin/env bash
# Build or install a local Python wheelhouse for RoboArm Docker deployments.
#
# Examples:
#   # Build full wheelhouse including optional perception stack (torch, transformers, pillow):
#   scripts/install_wheelhouse.sh --mode build --backend all --wheelhouse wheelhouse
#
#   # Builder stage for a single backend (optionally including perception):
#   scripts/install_wheelhouse.sh --mode build --backend coppelia --include-optional --wheelhouse /wheelhouse
#   scripts/install_wheelhouse.sh --mode build --backend pybullet --wheelhouse /wheelhouse
#
#   # Runtime stage (offline, zero compiler needed):
#   scripts/install_wheelhouse.sh --mode install --backend coppelia --wheelhouse /wheelhouse
#   scripts/install_wheelhouse.sh --mode install --backend all --wheelhouse /wheelhouse
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="install"
BACKEND="all"
INCLUDE_OPTIONAL=0
WHEELHOUSE="${REPO_ROOT}/wheelhouse"
PYTHON_BIN="${PYTHON_BIN:-}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/install_wheelhouse.sh [OPTIONS]

Build or install RoboArm dependencies from a local wheelhouse directory for
offline / Docker deployments.

Options:
  --mode <install|build>              Operation mode (default: install)
  --backend <all|pybullet|coppelia|common|perception>
                                      Dependency profile (default: all, which
                                      includes pybullet, coppelia, and optional
                                      perception requirements)
  --include-optional                  Also include optional requirements-perception.txt
                                      when using pybullet, coppelia, or common
  --wheelhouse <dir>                  Wheelhouse directory (default: <repo>/wheelhouse)
  --python <bin>                      Python interpreter to invoke (default: python3 or python)
  --dry-run                           Print commands without executing them
  -h, --help                          Show this help message and exit
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || die "--mode requires a value"
      MODE="$2"
      shift 2
      ;;
    --backend)
      [[ $# -ge 2 ]] || die "--backend requires a value"
      BACKEND="$2"
      shift 2
      ;;
    --include-optional)
      INCLUDE_OPTIONAL=1
      shift
      ;;
    --wheelhouse)
      [[ $# -ge 2 ]] || die "--wheelhouse requires a value"
      WHEELHOUSE="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || die "--python requires a value"
      PYTHON_BIN="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (use --help for usage)"
      ;;
  esac
done

case "${MODE}" in
  install|build) ;;
  *) die "invalid --mode '${MODE}'; expected 'install' or 'build'" ;;
esac

REQ_FILES=()
case "${BACKEND}" in
  pybullet)
    REQ_FILES=("${REPO_ROOT}/requirements-pybullet.txt")
    ;;
  coppelia)
    REQ_FILES=("${REPO_ROOT}/requirements-coppelia.txt")
    ;;
  common)
    REQ_FILES=("${REPO_ROOT}/requirements-common.txt")
    ;;
  perception)
    REQ_FILES=("${REPO_ROOT}/requirements-perception.txt")
    ;;
  all)
    # Intentionally includes optional requirements-perception.txt (torch/transformers/pillow)
    # so air-gapped and Docker offline builds can mirror the full dependency set in one
    # command. Use --backend coppelia or --backend pybullet for lightweight core installs.
    REQ_FILES=(
      "${REPO_ROOT}/requirements-pybullet.txt"
      "${REPO_ROOT}/requirements-coppelia.txt"
      "${REPO_ROOT}/requirements-perception.txt"
    )
    ;;
  *)
    die "invalid --backend '${BACKEND}'; expected all, pybullet, coppelia, common, or perception"
    ;;
esac

if [[ "${INCLUDE_OPTIONAL}" -eq 1 && "${BACKEND}" != "all" && "${BACKEND}" != "perception" ]]; then
  REQ_FILES+=("${REPO_ROOT}/requirements-perception.txt")
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    die "no python3 or python interpreter found on PATH (pass --python)"
  fi
fi

for req in "${REQ_FILES[@]}"; do
  [[ -f "${req}" ]] || die "requirements file not found: ${req}"
done

REQ_ARGS=()
for req in "${REQ_FILES[@]}"; do
  REQ_ARGS+=(-r "${req}")
done

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "dry-run: $*"
    return 0
  fi
  "$@"
}

if [[ "${MODE}" == "build" ]]; then
  run_cmd mkdir -p "${WHEELHOUSE}"
  run_cmd "${PYTHON_BIN}" -m pip wheel --wheel-dir="${WHEELHOUSE}" --no-cache-dir "${REQ_ARGS[@]}"
  echo "wheelhouse build complete: backend=${BACKEND} dir=${WHEELHOUSE}"
else
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    [[ -d "${WHEELHOUSE}" ]] || die "wheelhouse directory not found: ${WHEELHOUSE}"
    if ! find "${WHEELHOUSE}" -maxdepth 1 -type f -name '*.whl' -print -quit | grep -q .; then
      die "wheelhouse directory contains no .whl files: ${WHEELHOUSE}"
    fi
  fi
  run_cmd "${PYTHON_BIN}" -m pip install --no-index --find-links="${WHEELHOUSE}" --no-cache-dir "${REQ_ARGS[@]}"
  echo "wheelhouse install complete: backend=${BACKEND} dir=${WHEELHOUSE}"
fi
