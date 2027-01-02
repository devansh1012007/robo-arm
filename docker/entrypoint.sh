#!/usr/bin/env bash
set -euo pipefail

HOST="${ROBOARM_COPPELIA_HOST:-127.0.0.1}"
PORT="${ROBOARM_COPPELIA_PORT:-23000}"
LAB_NAME="${ROBOARM_COPPELIA_LAB:-dual_arm_handoff_lab}"
WAIT_SECONDS="${ROBOARM_COPPELIA_WAIT_S:-60}"
LOG_FILE="${ROBOARM_COPPELIA_LOG:-/tmp/coppelia-zmq.log}"

# Resolve CoppeliaSim executable across common image layouts.
resolve_coppelia_bin() {
  if [[ -n "${COPPELIASIM_BIN:-}" && -x "${COPPELIASIM_BIN}" ]]; then
    echo "${COPPELIASIM_BIN}"
    return 0
  fi
  for candidate in \
    "${COPPELIASIM_ROOT_DIR:-}/coppeliaSim.sh" \
    "${COPPELIASIM_PATH:-}/coppeliaSim.sh" \
    "/opt/coppeliaSim/coppeliaSim.sh" \
    "/opt/CoppeliaSim/coppeliaSim.sh"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  done
  local found
  found="$(find /opt /root /usr/local -maxdepth 3 -type f -name 'coppeliaSim.sh' 2>/dev/null | head -n 1 || true)"
  if [[ -n "${found}" ]]; then
    echo "${found}"
    return 0
  fi
  echo "error: could not locate coppeliaSim.sh (set COPPELIASIM_BIN or COPPELIASIM_ROOT_DIR)" >&2
  exit 1
}

wait_for_port() {
  local elapsed=0
  while (( elapsed < WAIT_SECONDS )); do
    if (echo > "/dev/tcp/${HOST}/${PORT}") >/dev/null 2>&1; then
      echo "CoppeliaSim ZMQ port ${HOST}:${PORT} is open."
      return 0
    fi
    if ! kill -0 "${COPPELIA_PID}" 2>/dev/null; then
      echo "error: CoppeliaSim exited prematurely; tail of ${LOG_FILE}:" >&2
      tail -n 40 "${LOG_FILE}" >&2 || true
      exit 1
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  echo "error: timed out after ${WAIT_SECONDS}s waiting for ${HOST}:${PORT}" >&2
  tail -n 40 "${LOG_FILE}" >&2 || true
  exit 1
}

cleanup() {
  if [[ -n "${COPPELIA_PID:-}" ]] && kill -0 "${COPPELIA_PID}" 2>/dev/null; then
    kill "${COPPELIA_PID}" 2>/dev/null || true
    wait "${COPPELIA_PID}" 2>/dev/null || true
  fi
}

# Remove stale Qt shared-memory lock files left behind after ungraceful shutdowns.
rm -f /tmp/qipc_*coppeliaSim* 2>/dev/null || true

COPPELIA_BIN="$(resolve_coppelia_bin)"
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"

xvfb-run -a -s "-screen 0 1280x1024x24" "${COPPELIA_BIN}" -h >"${LOG_FILE}" 2>&1 &
COPPELIA_PID=$!
trap cleanup EXIT INT TERM

wait_for_port

if [[ $# -eq 0 || "$1" == "serve" ]]; then
  echo "CoppeliaSim headless server ready (lab=${LAB_NAME}, engine=${ROBOARM_COPPELIA_ENGINE:-mujoco})."
  wait "${COPPELIA_PID}"
else
  exec "$@"
fi
