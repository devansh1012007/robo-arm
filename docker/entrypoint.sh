#!/usr/bin/env bash
set -euo pipefail

HOST="${ROBOARM_COPPELIA_HOST:-127.0.0.1}"
PORT="${ROBOARM_COPPELIA_PORT:-23000}"
LAB_NAME="${ROBOARM_COPPELIA_LAB:-dual_arm_handoff_lab}"
ENGINE="${ROBOARM_COPPELIA_ENGINE:-mujoco}"
WAIT_SECONDS="${ROBOARM_COPPELIA_WAIT_S:-60}"
LOG_FILE="${ROBOARM_COPPELIA_LOG:-/tmp/coppelia-zmq.log}"
START_SIM="${ROBOARM_START_SIM:-auto}"
COPPELIA_PGID=""
_CLEANED_UP=0

# Resolve CoppeliaSim executable across pinned and custom image layouts.
resolve_coppelia_bin() {
  if [[ -n "${COPPELIASIM_BIN:-}" && -x "${COPPELIASIM_BIN}" ]]; then
    echo "${COPPELIASIM_BIN}"
    return 0
  fi
  for candidate in \
    "${COPPELIASIM_ROOT_DIR:-}/coppeliaSim.sh" \
    "${ROBOARM_COPPELIASIM_ROOT:-}/coppeliaSim.sh" \
    "/opt/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04/coppeliaSim.sh" \
    "/opt/coppeliaSim/coppeliaSim.sh" \
    "/opt/CoppeliaSim/coppeliaSim.sh"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  done
  local found
  found="$(find /opt /usr/local -maxdepth 3 -type f -name 'coppeliaSim.sh' 2>/dev/null | head -n 1 || true)"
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
    if ! kill -0 "${COPPELIA_PGID}" 2>/dev/null; then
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
  if [[ "${_CLEANED_UP}" == "1" ]]; then
    return 0
  fi
  _CLEANED_UP=1
  if [[ -n "${COPPELIA_PGID:-}" ]] && kill -0 "${COPPELIA_PGID}" 2>/dev/null; then
    # Terminate the entire setsid process group (xvfb-run + Xvfb + coppeliaSim).
    kill -TERM -- "-${COPPELIA_PGID}" 2>/dev/null || kill -TERM "${COPPELIA_PGID}" 2>/dev/null || true
    wait "${COPPELIA_PGID}" 2>/dev/null || true
  fi
  rm -f /tmp/qipc_*coppeliaSim* 2>/dev/null || true
}

start_coppelia() {
  # Remove stale Qt shared-memory lock files left behind after ungraceful shutdowns.
  rm -f /tmp/qipc_*coppeliaSim* 2>/dev/null || true
  local coppelia_bin
  coppelia_bin="$(resolve_coppelia_bin)"
  export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
  # Register cleanup trap before spawning to avoid any race window.
  trap cleanup EXIT
  trap 'cleanup; exit 130' INT
  trap 'cleanup; exit 143' TERM
  setsid xvfb-run -a -s "-screen 0 1280x1024x24" \
    "${coppelia_bin}" -h "-GzmqRemoteApi.rpcPort=${PORT}" >"${LOG_FILE}" 2>&1 &
  COPPELIA_PGID=$!
  wait_for_port
}

CMD="${1:-serve}"

case "${CMD}" in
  serve)
    start_coppelia
    echo "CoppeliaSim headless server ready (port=${PORT}, lab=${LAB_NAME}, engine=${ENGINE})."
    wait "${COPPELIA_PGID}"
    ;;
  run-lab)
    shift
    start_coppelia
    # Run as child (not exec) so EXIT/INT/TERM trap cleanly shuts down CoppeliaSim.
    python3 /app/src/backend/scripts/run_coppelia_lab.py \
      --lab "${LAB_NAME}" \
      --host "${HOST}" \
      --port "${PORT}" \
      --engine "${ENGINE}" \
      "$@"
    ;;
  *)
    # Arbitrary utility commands (e.g. bash, unittest) skip CoppeliaSim unless
    # ROBOARM_START_SIM=1 is explicitly requested.
    if [[ "${START_SIM}" == "1" ]]; then
      start_coppelia
      "$@"
    else
      exec "$@"
    fi
    ;;
esac
