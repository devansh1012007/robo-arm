import math
import os
from dataclasses import dataclass
from pathlib import Path

# Central model/provider policy for the CLI and every benchmark runner.
MODEL = "muse-ember-1.1"
MODEL_NAME = "Muse Ember 1.1"
BASE_URL = "https://opencode.ai/inference/go/openai/v1"
CATALOG_URL = "https://opencode.ai/inference/go/v1/models"  # public catalog, no auth (benchmarks/model_catalog.py)
API_KEY_ENV = "OPENAI_API_KEY"
# VLA evaluation requires image input. The selected default is image-capable.
MODEL_INPUT_MODALITIES = frozenset({"text", "image"})
MODEL_STRUCTURED_OUTPUT = True
MODEL_INPUT_PRICE = 0.07
MODEL_OUTPUT_PRICE = 0.35
REQUIRE_IMAGE_INPUT = True

# Model-request transport policy (consumed by roboarm.intent).
# Recalibrated from live traces (docs/BENCHMARK_FAILURE_ANALYSIS.md): the
# 2026-12-31 benchmark run recorded median per-request latency of 8.9 s and
# p95 of 61.9 s, 56 per-attempt read timeouts at the old 20 s cap, and 16
# requests that only succeeded after a timed-out attempt was retried. That
# p95 is request-level latency spanning retries and backoff (the old ceiling
# was 3*20 + 0.5 + 1.0 = 61.5 s, and 14 of 106 requests exhausted all
# attempts), and no per-attempt timings were recorded, so it cannot justify
# a per-attempt value directly. The 60 s default is a judgment above the
# analysis's suggested 40 s comparison value, motivated by those 16
# recoveries-after-timeout and 56 read timeouts; it is env-tunable, and a
# live re-run on fixed seeds is still required to measure its effect.
# Attempt count stays at three. The policy is re-resolved per request
# (per turn), so an env/.env edit mid-episode applies from the next turn;
# each request trace records the policy in effect.
# Default nominal worst case per turn: 3 * 60 s + backoff ceilings
# (1 s + 2 s) = 183 s. urllib applies the timeout per socket operation
# (connect/read), not as a total deadline, so a slow-dripping response can
# exceed this nominal budget.
MODEL_REQUEST_TIMEOUT_SECONDS = 60.0
MODEL_REQUEST_MAX_ATTEMPTS = 3
MODEL_REQUEST_BACKOFF_BASE_SECONDS = 1.0
MODEL_REQUEST_BACKOFF_MAX_SECONDS = 8.0
MODEL_REQUEST_TIMEOUT_ENV = "ROBOARM_MODEL_TIMEOUT_SECONDS"
MODEL_REQUEST_MAX_ATTEMPTS_ENV = "ROBOARM_MODEL_MAX_ATTEMPTS"
MODEL_REQUEST_BACKOFF_BASE_ENV = "ROBOARM_MODEL_BACKOFF_BASE_SECONDS"
MODEL_REQUEST_BACKOFF_MAX_ENV = "ROBOARM_MODEL_BACKOFF_MAX_SECONDS"
# Upper bounds guard against env typos (e.g. 1e9) turning one turn into an
# hours-long hang: 600 s is 10x the default timeout and far above any
# observed latency; 10 attempts is >3x the default count. Per-field caps
# alone compose to 10*600 + 9*600 = 11400 s (~3.2 h), so the combined
# nominal worst case is additionally capped at 600 s -- the same magnitude
# as the largest single-field cap, ~3.3x the 183 s default, still leaving
# room for slower endpoints (120 s x 3 attempts = 363 s).
MODEL_REQUEST_TIMEOUT_UPPER_BOUND_SECONDS = 600.0
MODEL_REQUEST_MAX_ATTEMPTS_UPPER_BOUND = 10
MODEL_REQUEST_BACKOFF_UPPER_BOUND_SECONDS = 600.0
MODEL_REQUEST_WORST_CASE_UPPER_BOUND_SECONDS = 600.0

# Simulator backend selection (consumed by roboarm.backends and threaded
# through the harness, CLI, and benchmark runners). PyBullet stays the
# default and the CI reference; the CoppeliaSim backend is additive and
# optional -- it is never a required import. Like the model-request policy,
# every value is resolved at CALL time (never at import), so an env/.env
# edit applies to the next episode. An explicit ``sim_backend`` argument or
# ``--sim-backend`` flag always wins over the environment.
SIM_BACKEND_ENV = "ROBOARM_SIM_BACKEND"
SIM_BACKEND_DEFAULT = "pybullet"
SIM_BACKENDS = ("pybullet", "coppeliasim")
# Connection and physics-engine settings for the CoppeliaSim backend. Engine
# names follow the accepted contract (ADR 0001 section 4 and
# docs/COPPELIASIM_SETUP.md): lower-case, matched case-insensitively and
# normalised to the canonical spelling, which is also the string the backend
# reports back as ``physics_engine``. Only the engines the backend implements
# are accepted (MuJoCo is the first track, Bullet the control run); ODE and
# Newton are rejected here, before any artifact or episode, until the backend
# supports them. The port bound is the largest valid TCP port.
COPPELIA_HOST_ENV = "ROBOARM_COPPELIA_HOST"
COPPELIA_HOST_DEFAULT = "127.0.0.1"
COPPELIA_PORT_ENV = "ROBOARM_COPPELIA_PORT"
COPPELIA_PORT_DEFAULT = 23000
COPPELIA_PORT_UPPER_BOUND = 65535
COPPELIA_ENGINE_ENV = "ROBOARM_COPPELIA_ENGINE"
COPPELIA_ENGINE_DEFAULT = "mujoco"
COPPELIA_ENGINES = ("mujoco", "bullet")
COPPELIA_AUTO_LAUNCH_ENV = "ROBOARM_COPPELIA_AUTO_LAUNCH"
COPPELIA_AUTO_LAUNCH_DEFAULT = False
COPPELIA_BIN_ENV = "ROBOARM_COPPELIA_BIN"
COPPELIA_BIN_DEFAULT = ""
# Pip distribution of the ZeroMQ remote API client; its installed version is
# the ``remote_api_version`` every simulator report records (None when the
# optional client is not installed).
COPPELIA_CLIENT_PACKAGE = "coppeliasim-zmqremoteapi-client"


@dataclass(frozen=True)
class ModelRequestPolicy:
    """Per-attempt timeout, attempt count, and backoff bounds for one model turn."""

    timeout_seconds: float = MODEL_REQUEST_TIMEOUT_SECONDS
    max_attempts: int = MODEL_REQUEST_MAX_ATTEMPTS
    backoff_base_seconds: float = MODEL_REQUEST_BACKOFF_BASE_SECONDS
    backoff_max_seconds: float = MODEL_REQUEST_BACKOFF_MAX_SECONDS

    def __post_init__(self) -> None:
        timeout = self._coerce_number("timeout", self.timeout_seconds)
        if not math.isfinite(timeout):
            raise ValueError(f"model request timeout must be finite, got {timeout!r}")
        if timeout <= 0:
            raise ValueError(f"model request timeout must be > 0, got {timeout!r}")
        if timeout > MODEL_REQUEST_TIMEOUT_UPPER_BOUND_SECONDS:
            raise ValueError(
                f"model request timeout must be <= {MODEL_REQUEST_TIMEOUT_UPPER_BOUND_SECONDS:g}s, got {timeout!r}"
            )
        object.__setattr__(self, "timeout_seconds", timeout)
        attempts = self.max_attempts
        if isinstance(attempts, bool) or not isinstance(attempts, int):
            if isinstance(attempts, float) and attempts.is_integer():
                attempts = int(attempts)
                object.__setattr__(self, "max_attempts", attempts)
            else:
                raise ValueError(
                    f"model request max attempts must be a positive integer, got {self.max_attempts!r}"
                )
        if attempts < 1:
            raise ValueError(f"model request max attempts must be >= 1, got {attempts!r}")
        if attempts > MODEL_REQUEST_MAX_ATTEMPTS_UPPER_BOUND:
            raise ValueError(
                f"model request max attempts must be <= {MODEL_REQUEST_MAX_ATTEMPTS_UPPER_BOUND}, got {attempts!r}"
            )
        coerced = {}
        for name, attr, value in (
            ("backoff base", "backoff_base_seconds", self.backoff_base_seconds),
            ("backoff max", "backoff_max_seconds", self.backoff_max_seconds),
        ):
            number = self._coerce_number(name, value)
            if not math.isfinite(number):
                raise ValueError(f"model request {name} must be finite, got {number!r}")
            if number < 0:
                raise ValueError(f"model request {name} must be >= 0, got {number!r}")
            if number > MODEL_REQUEST_BACKOFF_UPPER_BOUND_SECONDS:
                raise ValueError(
                    f"model request {name} must be <= {MODEL_REQUEST_BACKOFF_UPPER_BOUND_SECONDS:g}s, got {number!r}"
                )
            coerced[attr] = number
        if coerced["backoff_max_seconds"] < coerced["backoff_base_seconds"]:
            raise ValueError(
                "model request backoff max must be >= backoff base, got "
                f"max={coerced['backoff_max_seconds']!r}, base={coerced['backoff_base_seconds']!r}"
            )
        for attr, number in coerced.items():
            object.__setattr__(self, attr, number)
        worst_case = self.worst_case_seconds
        if worst_case > MODEL_REQUEST_WORST_CASE_UPPER_BOUND_SECONDS:
            raise ValueError(
                f"model request worst_case_seconds {worst_case!r}s exceeds combined cap "
                f"{MODEL_REQUEST_WORST_CASE_UPPER_BOUND_SECONDS:g}s "
                f"(timeout_seconds={timeout!r}, max_attempts={attempts!r}, "
                f"backoff_base_seconds={coerced['backoff_base_seconds']!r}, "
                f"backoff_max_seconds={coerced['backoff_max_seconds']!r}); "
                "lower the combined worst case to fit"
            )

    @staticmethod
    def _coerce_number(name: str, value) -> float:
        if isinstance(value, bool):
            raise ValueError(f"model request {name} must be a number, got {value!r}")
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError(f"model request {name} must be a number, got {value!r}") from None

    def backoff_ceiling(self, attempt: int) -> float:
        """Deterministic ceiling for the delay after zero-based ``attempt`` (before jitter)."""
        return min(self.backoff_max_seconds, self.backoff_base_seconds * (2 ** attempt))

    @property
    def worst_case_seconds(self) -> float:
        """Nominal per-turn budget: every attempt times out, at backoff ceilings."""
        backoff = sum(self.backoff_ceiling(attempt) for attempt in range(self.max_attempts - 1))
        return self.max_attempts * self.timeout_seconds + backoff


@dataclass(frozen=True)
class CoppeliaSettings:
    """Connection endpoint and physics engine for the optional CoppeliaSim backend.

    ``engine`` is normalised to the canonical lower-case name from
    ``COPPELIA_ENGINES`` (case-insensitive); any other value is rejected.
    """

    host: str = COPPELIA_HOST_DEFAULT
    port: int = COPPELIA_PORT_DEFAULT
    engine: str = COPPELIA_ENGINE_DEFAULT
    auto_launch: bool = COPPELIA_AUTO_LAUNCH_DEFAULT
    coppelia_bin: str = COPPELIA_BIN_DEFAULT

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError(f"coppelia host must be a non-empty string, got {self.host!r}")
        object.__setattr__(self, "host", self.host.strip())
        port = self.port
        if isinstance(port, bool) or not isinstance(port, int):
            raise ValueError(f"coppelia port must be an integer, got {self.port!r}")
        if not 1 <= port <= COPPELIA_PORT_UPPER_BOUND:
            raise ValueError(
                f"coppelia port must be between 1 and {COPPELIA_PORT_UPPER_BOUND}, got {port!r}")
        # Case-insensitive: the value is normalised to the canonical
        # lower-case name, whichever spelling the caller or the environment used.
        engine = self.engine.strip().lower() if isinstance(self.engine, str) else self.engine
        if engine not in COPPELIA_ENGINES:
            raise ValueError(f"coppelia engine must be one of {COPPELIA_ENGINES}, got {self.engine!r}")
        object.__setattr__(self, "engine", engine)
        if not isinstance(self.auto_launch, bool):
            raise ValueError(f"coppelia auto_launch must be a boolean, got {self.auto_launch!r}")
        if not isinstance(self.coppelia_bin, str):
            raise ValueError(f"coppelia bin must be a string, got {self.coppelia_bin!r}")
        object.__setattr__(self, "coppelia_bin", self.coppelia_bin.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def _env_int(name: str, default: int, *, upper_bound: int | None = None) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if upper_bound is not None and value > upper_bound:
        raise ValueError(f"{name} must be <= {upper_bound}, got {value!r}")
    return value


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, "").strip() or default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    folded = raw.lower()
    if folded in ("1", "true", "yes", "on"):
        return True
    if folded in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (true/false/1/0/yes/no/on/off), got {raw!r}")


def _env_choice(name: str, default: str, allowed: tuple[str, ...], *, fold_case: bool = False) -> str:
    """One of ``allowed`` (or ``default`` when unset); ``fold_case`` matches and returns lower-case."""
    raw = _env_str(name, "")
    if not raw:
        return default
    value = raw.lower() if fold_case else raw
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {raw!r}")
    return value


def model_request_policy() -> ModelRequestPolicy:
    """Resolve the model-request policy, honouring ROBOARM_MODEL_* env overrides."""
    load_local_env()
    try:
        return ModelRequestPolicy(
            timeout_seconds=_env_float(MODEL_REQUEST_TIMEOUT_ENV, MODEL_REQUEST_TIMEOUT_SECONDS),
            max_attempts=_env_int(MODEL_REQUEST_MAX_ATTEMPTS_ENV, MODEL_REQUEST_MAX_ATTEMPTS),
            backoff_base_seconds=_env_float(MODEL_REQUEST_BACKOFF_BASE_ENV, MODEL_REQUEST_BACKOFF_BASE_SECONDS),
            backoff_max_seconds=_env_float(MODEL_REQUEST_BACKOFF_MAX_ENV, MODEL_REQUEST_BACKOFF_MAX_SECONDS),
        )
    except ValueError as exc:
        # Re-raise with the offending variable named where validation failed.
        names = {
            "worst_case_seconds": (
                f"{MODEL_REQUEST_TIMEOUT_ENV}+{MODEL_REQUEST_MAX_ATTEMPTS_ENV}"
                f"+{MODEL_REQUEST_BACKOFF_BASE_ENV}+{MODEL_REQUEST_BACKOFF_MAX_ENV}"
            ),
            "timeout": MODEL_REQUEST_TIMEOUT_ENV,
            "max attempts": MODEL_REQUEST_MAX_ATTEMPTS_ENV,
            "backoff base": MODEL_REQUEST_BACKOFF_BASE_ENV,
            "backoff max": MODEL_REQUEST_BACKOFF_MAX_ENV,
        }
        for label, env_name in names.items():
            if label in str(exc):
                raise ValueError(f"{env_name}: {exc}") from exc
        raise


def model_request_policy_sources() -> dict[str, str]:
    """Per-field provenance of ``model_request_policy()`` (#40).

    ``"env"`` if the ``ROBOARM_MODEL_*`` variable is present with a
    non-empty stripped value at resolution time, after
    ``load_local_env()`` has run -- this includes ``.env``-file-sourced
    values, which are indistinguishable from shell values by then and
    must never be read as "shell-exported". ``"default"`` when absent,
    empty, or whitespace-only, mirroring ``_env_float``/``_env_int``.
    Presence only; values are never read beyond emptiness, so nothing
    can leak through this helper.
    """
    load_local_env()

    def source(name: str) -> str:
        return "env" if os.getenv(name, "").strip() else "default"

    return {
        "timeout_seconds": source(MODEL_REQUEST_TIMEOUT_ENV),
        "max_attempts": source(MODEL_REQUEST_MAX_ATTEMPTS_ENV),
        "backoff_base_seconds": source(MODEL_REQUEST_BACKOFF_BASE_ENV),
        "backoff_max_seconds": source(MODEL_REQUEST_BACKOFF_MAX_ENV),
    }


def sim_backend() -> str:
    """Resolve the simulator backend name, honouring ``ROBOARM_SIM_BACKEND``.

    ``.env`` is loaded first because the scripted evaluators never import
    ``intent`` (which would otherwise load it); an unknown name raises
    ``ValueError`` naming the variable.
    """
    load_local_env()
    return _env_choice(SIM_BACKEND_ENV, SIM_BACKEND_DEFAULT, SIM_BACKENDS)


def coppelia_settings() -> CoppeliaSettings:
    """Resolve the CoppeliaSim connection/engine settings from ``ROBOARM_COPPELIA_*``.

    ``.env`` is loaded first (see :func:`sim_backend`). A parse or range
    error already names the offending variable; a value that only the
    dataclass can reject (e.g. a port below 1) is re-raised with the
    variable name prefixed, mirroring :func:`model_request_policy`.
    """
    load_local_env()
    try:
        return CoppeliaSettings(
            host=_env_str(COPPELIA_HOST_ENV, COPPELIA_HOST_DEFAULT),
            port=_env_int(COPPELIA_PORT_ENV, COPPELIA_PORT_DEFAULT, upper_bound=COPPELIA_PORT_UPPER_BOUND),
            engine=_env_choice(COPPELIA_ENGINE_ENV, COPPELIA_ENGINE_DEFAULT, COPPELIA_ENGINES, fold_case=True),
            auto_launch=_env_bool(COPPELIA_AUTO_LAUNCH_ENV, COPPELIA_AUTO_LAUNCH_DEFAULT),
            coppelia_bin=_env_str(COPPELIA_BIN_ENV, COPPELIA_BIN_DEFAULT),
        )
    except ValueError as exc:
        for label, env_name in (
            ("host", COPPELIA_HOST_ENV),
            ("port", COPPELIA_PORT_ENV),
            ("engine", COPPELIA_ENGINE_ENV),
            ("auto_launch", COPPELIA_AUTO_LAUNCH_ENV),
            ("bin", COPPELIA_BIN_ENV),
        ):
            if str(exc).startswith(f"coppelia {label} "):
                raise ValueError(f"{env_name}: {exc}") from exc
        raise


def supports_image(model_id: str, modalities=None) -> bool:
    """Resolve image support from supplied catalog metadata or default settings."""
    declared = MODEL_INPUT_MODALITIES if model_id == MODEL else modalities
    if not declared:
        return False
    return any(item == "image" or str(item).startswith("image/") for item in declared)


def load_local_env(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE entries without overriding the shell environment."""
    file = Path(path)
    if not file.is_file():
        return
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        val = value.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        os.environ.setdefault(key.strip(), val)

