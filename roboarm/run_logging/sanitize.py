"""Secret redaction for run artifacts (domain-independent).

Mapping keys are matched after normalization (lowercase, ``-``/``.`` ->
``_``): any key containing a credential substring (``api_key``, ``token``,
``secret``, ``auth``, ``session``, ``cookie``, ``password``, ``credential``,
...) or exactly ``headers`` has its value replaced. Numeric token-count
fields (``total_tokens`` etc.) and the narrative key ``author`` are kept.
String values additionally have environment credential values, bearer
tokens, ``sk-...`` tokens, and credential URL query parameters scrubbed.
Free text likewise has credential ``key[:=]value`` assignments (including
JSON-in-string and header forms), ``Authorization`` scheme/raw values, and
credential URL userinfo passwords, ``sig`` parameters, and credential
path segments scrubbed. Mapping-valued ``*_tokens_details``/``tokens``
usage subtrees recurse counts-only (numeric/``None`` leaves and
non-secret key names kept; secret-shaped keys and all other leaves
redacted), while other token-shaped dicts stay wholesale-redacted.
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_API_KEY_ENV_FALLBACK = "OPENAI_API_KEY"
_SECRET_ENV_NAMES = (_API_KEY_ENV_FALLBACK, "OPENCODE_SESSION_ID")
_SECRET_ENV_HINTS = (
    "API_KEY", "SECRET", "TOKEN", "PASSWORD", "AUTHORIZATION",
    "SESSION", "CREDENTIAL", "PRIVATE",
)
_REDACTED = "[REDACTED]"

_KEY_SUBSTRINGS = (
    "api_key", "apikey", "token", "secret", "auth", "session", "cookie",
    "password", "credential", "passwd", "private_key", "accesskey",
    "access_key", "signature",
)
_EXACT_SECRET_KEYS = {"headers", "key"}
# Narrative/benign keys that contain a substring spuriously.
_BENIGN_KEYS = {"author", "authors", "authority"}
# Numeric usage counts are not credentials.
_TOKEN_COUNT_SUFFIX = "_tokens"
_TOKEN_DETAILS_SUFFIX = "_tokens_details"
_TOKEN_COUNT_KEYS = {"tokens", "token_count", "max_tokens"}

_BEARER_RE = re.compile(r"(?i)\bBearer\s+\S+")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
# Bare "token <value>" in free text (e.g. exception messages). Bounded to
# credential-shaped values (contains a digit, '-'/'_'/'.', or is long) so
# narrative like "token count is 3" survives.
_TOKEN_VALUE_RE = re.compile(r"(?i)\b(token)(\s+)(\S+)")
_URL_PARAM_RE = re.compile(r"([?&])([A-Za-z0-9_.\-~]+)=([^&\s\"'<>]+)")
_NUMERIC_VALUE_RE = re.compile(r"-?\d+(\.\d+)?")
# Free-text credential assignment: bare key=value, header key: value, and
# JSON-in-string pairs. The key is gated by _key_is_secret in the callback,
# so the vocabulary lives in exactly one place. Unquoted values stop at
# whitespace and JSON/URL/sentence delimiters (notably `[`, so an existing
# [REDACTED] never re-matches). Quoted values may carry escaped (double-
# encoded JSON) delimiters: an optional backslash before the opening and
# closing quote, preserved in reconstruction; a backslash-quote inside the
# value ends it (the documented escaped-quote-inside-secret residual).
# The key is bounded to 64 chars total (issue #124): real credential keys
# are far shorter, a match can still start within 64 chars of a separator
# inside a longer run, and each failed attempt is O(64) so scanning a long
# unspaced run stays linear instead of quadratic. The candidate unquoted
# value is likewise bounded to 64 chars so a preserved match never rescans
# a long token; a value that is actually redacted is extended to the full
# token end by the scanner (see _credential_assignment_replacement).
_CREDENTIAL_ASSIGNMENT_RE = re.compile(
    r"(?P<prefix>\\?[\"']?)"
    r"(?P<key>[A-Za-z][A-Za-z0-9_.\-~]{0,63})"
    r"(?P<kquote>\\?[\"']?)"
    r"(?P<sep>\s*[:=]\s*)"
    r"(?:(?P<vqopen>\\?\")(?P<vq>(?:[^\"\\]|\\(?!\"))*)(?P<vqclose>\\?\")"
    r"|(?P<vsopen>\\?')(?P<vs>(?:[^'\\]|\\(?!'))*)(?P<vsclose>\\?')"
    r"|(?P<vu>[^\s\"',;&<>\[\]\)}]{1,64}))"
)
_UNQUOTED_VALUE_TAIL_RE = re.compile(r"[^\s\"',;&<>\[\]\)}]*")
_AUTHORIZATION_RE = re.compile(
    r"(?i)\b(authorization)(\s*[:=]\s*)"
    r"(?:([A-Za-z][A-Za-z0-9_-]*)\s+)?"
    # The [REDACTED] alternative keeps an already-redacted scheme+payload
    # (Authorization=Basic [REDACTED]) a fixed point instead of letting
    # the single-token `=` rule re-redact the scheme word on a re-pass.
    r"((?:\[REDACTED\]|[^\s,;\"'<>\[\]\)}]+))"
)
# Scheme and username are bounded for the same linearity reason as the
# credential key above (issue #124); real values are far shorter.
_URL_USERINFO_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9+.\-]{0,31}://[^\s/:@\"'<>]{1,64}:)([^\s/@\"'<>]+)(@)"
)
_CREDENTIAL_PATH_RE = re.compile(
    r"(?i)/(api[-_]?key|credentials|credential|signature|token|secret|"
    r"session|password|passwd|sig|reset)/([^\s/\"'<>?#\[\]\)},;]+)"
)


def _secret_values() -> list[str]:
    values: set[str] = set()
    for name, value in os.environ.items():
        upper = name.upper()
        if value and len(value) >= 4 and (
            name in _SECRET_ENV_NAMES or any(hint in upper for hint in _SECRET_ENV_HINTS)
        ):
            values.add(value)
    return sorted(values, key=len, reverse=True)


def _normalize_key(key: Any) -> str:
    return re.sub(r"[-.]", "_", str(key).lower())


def _key_is_secret(key: Any) -> bool:
    normalized = _normalize_key(key)
    if normalized in _BENIGN_KEYS:
        return False
    # `sig` as a whole `_`-component only (exact/prefix/interior/suffix):
    # substring matching would falsely redact design/assign/signal.
    if "sig" in normalized.split("_"):
        return True
    if normalized in _EXACT_SECRET_KEYS:
        return True
    return any(sub in normalized for sub in _KEY_SUBSTRINGS)


def _is_token_count_name(normalized: str) -> bool:
    return normalized in _TOKEN_COUNT_KEYS or normalized.endswith(_TOKEN_COUNT_SUFFIX)


def _is_token_count_key(normalized: str, value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return _is_token_count_name(normalized)


def _is_tokens_details_key(normalized: str) -> bool:
    return normalized == "tokens_details" or normalized.endswith(_TOKEN_DETAILS_SUFFIX)


def _is_credential_shaped(value: str) -> bool:
    # Bound for unquoted-colon assignments and single-token Authorization
    # values, so narrative like "token: expected ..." survives. (The bare
    # "token <value>" rule above keeps its own looser bound, as before.)
    if len(value) >= 12:
        return True
    return len(value) >= 8 and (
        any(ch.isdigit() for ch in value) or any(c in value for c in "-_./+=")
    )


def _redact_url_params(text: str) -> str:
    def replace(match: re.Match) -> str:
        param = match.group(2)
        if _key_is_secret(param):
            return f"{match.group(1)}{param}={_REDACTED}"
        return match.group(0)
    return _URL_PARAM_RE.sub(replace, text)


def _redact_bare_token(match: re.Match) -> str:
    value = match.group(3)
    if any(ch.isdigit() for ch in value) or any(c in value for c in "-_.") or len(value) >= 12:
        return f"{match.group(1)}{match.group(2)}{_REDACTED}"
    return match.group(0)


def _credential_assignment_replacement(
    match: re.Match, text: str,
) -> tuple[str | None, int]:
    """Return (replacement, next_index) for one candidate match.

    ``replacement is None`` means preserve the match verbatim and resume
    scanning at ``next_index`` (after the key, so an assignment nested in
    the value can still fire without re-matching key suffixes; a purely
    numeric token-count value resumes at its end, as it contains no key
    start). Otherwise ``next_index`` is the effective match end, extended
    to the full token end for a redacted unquoted value that hit the
    64-char candidate bound.
    """
    key = match.group("key")
    key_end = match.end("key")
    normalized = _normalize_key(key)
    if not _key_is_secret(key):
        return None, key_end
    if match.group("vq") is not None:
        value = match.group("vq")
        open_delim, close_delim, quoted = match.group("vqopen"), match.group("vqclose"), True
    elif match.group("vs") is not None:
        value = match.group("vs")
        open_delim, close_delim, quoted = match.group("vsopen"), match.group("vsclose"), True
    else:
        value, open_delim, close_delim, quoted = match.group("vu"), "", "", False
    if not value:
        return None, key_end
    # Unquoted Authorization assignments are left to the Authorization
    # rule below so a scheme+payload pair is consumed together
    # (Authorization=Basic <v> must not strand the payload).
    if normalized == "authorization" and not quoted:
        return None, key_end
    effective_end = match.end()
    full_value = value
    if not quoted and len(value) == 64:
        tail = _UNQUOTED_VALUE_TAIL_RE.match(text, match.end())
        if tail is not None and tail.end() > match.end():
            effective_end = tail.end()
            full_value = value + tail.group(0)
    # Numeric token counts in stringified usage stay, mirroring the
    # structured path; bare token=42 / password=1234 are not carved out.
    if _is_token_count_name(normalized) and _NUMERIC_VALUE_RE.fullmatch(full_value):
        return None, effective_end
    sep = match.group("sep")
    # Strong anchors (`=` separator, quoted value) redact any non-empty
    # value; an unquoted colon needs a hyphenated header name or a
    # credential-shaped value (the bounded candidate already decides
    # shapedness: 64 chars is past the >=12 bound).
    if "=" not in sep and not quoted and "-" not in key \
            and not _is_credential_shaped(full_value):
        return None, key_end
    return (
        f"{match.group('prefix')}{key}{match.group('kquote')}{sep}"
        f"{open_delim}{_REDACTED}{close_delim}",
        effective_end,
    )


def _redact_credential_assignments(text: str) -> str:
    parts: list[str] = []
    copied_until = 0
    cursor = 0
    while True:
        match = _CREDENTIAL_ASSIGNMENT_RE.search(text, cursor)
        if match is None:
            break
        replacement, next_index = _credential_assignment_replacement(match, text)
        if replacement is None:
            # Do not consume a preserved match: an assignment nested in
            # its value ({"note": "api_key=..."}) must still be found.
            # Resume after the key so suffixes of a benign key (author in
            # "author=Ada") are not re-matched as secret keys.
            cursor = next_index
            continue
        parts.append(text[copied_until:match.start()])
        parts.append(replacement)
        copied_until = next_index
        cursor = next_index
    parts.append(text[copied_until:])
    return "".join(parts)


def _redact_authorization(match: re.Match) -> str:
    _word, sep, scheme, value = match.groups()
    if scheme is not None:
        return f"{match.group(1)}{sep}{scheme} {_REDACTED}"
    if "=" in sep or _is_credential_shaped(value):
        return f"{match.group(1)}{sep}{_REDACTED}"
    return match.group(0)


def _redact_url_userinfo(match: re.Match) -> str:
    return f"{match.group(1)}{_REDACTED}{match.group(3)}"


def _redact_credential_path(match: re.Match) -> str:
    return f"/{match.group(1)}/{_REDACTED}"


def redact_text(text: str) -> str:
    for secret in _secret_values():
        text = text.replace(secret, _REDACTED)
    text = _URL_USERINFO_RE.sub(_redact_url_userinfo, text)
    text = _redact_credential_assignments(text)
    text = _AUTHORIZATION_RE.sub(_redact_authorization, text)
    text = _BEARER_RE.sub(f"Bearer {_REDACTED}", text)
    text = _SK_RE.sub(_REDACTED, text)
    text = _TOKEN_VALUE_RE.sub(_redact_bare_token, text)
    text = _redact_url_params(text)
    return _CREDENTIAL_PATH_RE.sub(_redact_credential_path, text)


def _sanitize_usage_detail(value: Any) -> Any:
    """Counts-only recursion below a usage-detail root (issue #33).

    Stricter than ``sanitize``: below a root only non-bool numeric and
    ``None`` leaves survive (plus key names that are not secret-shaped);
    secret-shaped keys redact whole at any depth, and every other leaf
    (string, bool, bytes, Path, object) redacts whole. Outputs are
    fixed points, so double-sanitize writer paths stay idempotent.
    """
    if isinstance(value, Mapping):
        cleaned = {}
        for key, item in value.items():
            key_text = redact_text(str(key))
            normalized = _normalize_key(key)
            if _key_is_secret(key) and not _is_token_count_name(normalized) \
                    and not _is_tokens_details_key(normalized):
                cleaned[key_text] = _REDACTED
            else:
                cleaned[key_text] = _sanitize_usage_detail(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_usage_detail(item) for item in value]
    if isinstance(value, np.ndarray):
        return _sanitize_usage_detail(value.tolist())
    if isinstance(value, np.generic):
        return _sanitize_usage_detail(value.item())
    if value is None or (
        isinstance(value, (int, float)) and not isinstance(value, bool)
    ):
        return value
    return _REDACTED


def sanitize(value: Any) -> Any:
    """Return a JSON-safe copy with credential material redacted."""
    if isinstance(value, Mapping):
        cleaned = {}
        for key, item in value.items():
            key_text = redact_text(str(key))
            normalized = _normalize_key(key)
            # Absence is not a secret: a None token-count field (never-seen
            # usage total) stays None instead of becoming "[REDACTED]".
            # The same applies to None usage-detail fields (issue #33).
            is_token_count = _is_token_count_name(normalized)
            is_detail_name = _is_tokens_details_key(normalized)
            if item is None and (is_token_count or is_detail_name):
                cleaned[key_text] = None
            elif isinstance(item, Mapping) and (
                is_detail_name or normalized == "tokens"
            ):
                # Known usage-detail root: recurse counts-only instead of
                # wholesale-redacting the breakdown (issue #33).
                cleaned[key_text] = _sanitize_usage_detail(item)
            elif _key_is_secret(key) and not _is_token_count_key(normalized, item):
                cleaned[key_text] = _REDACTED
            else:
                cleaned[key_text] = sanitize(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return sanitize(asdict(value))
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, np.generic):
        return sanitize(value.item())
    if isinstance(value, Path):
        return redact_text(str(value))
    if isinstance(value, str):
        return redact_text(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if hasattr(value, "__dict__"):
        return sanitize(vars(value))
    return redact_text(str(value))


def json_default(value: Any) -> Any:
    """``json.dumps`` fallback for values sanitize() may have passed through."""
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")
