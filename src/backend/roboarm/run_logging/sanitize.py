"""Secret redaction for run artifacts (domain-independent).

Mapping keys are matched after normalization (lowercase, ``-``/``.`` ->
``_``): any key containing a credential substring (``api_key``, ``token``,
``secret``, ``auth``, ``session``, ``cookie``, ``password``, ``credential``,
...) or exactly ``headers`` has its value replaced. Numeric token-count
fields (``total_tokens`` etc.) and the narrative key ``author`` are kept.
String values additionally have environment credential values, bearer
tokens, ``sk-...`` tokens, and credential URL query parameters scrubbed.
Free text likewise has credential ``key[:=]value`` assignments (including
JSON-in-string and header forms), ``Authorization`` scheme/raw values
(including multi-parameter ``Digest`` values), and
credential URL userinfo passwords, ``sig`` parameters, and credential
path segments scrubbed. Mapping-valued ``*_tokens_details``/``tokens``
usage subtrees recurse counts-only (numeric/``None`` leaves and
non-secret key names kept; secret-shaped keys and all other leaves
redacted), while other token-shaped dicts stay wholesale-redacted.
Non-finite float leaves (``NaN``/``±Infinity``) become the string
markers ``"NaN"``/``"Infinity"``/``"-Infinity"`` in detail subtrees and
generic numeric keeps alike (#153), so sanitized output survives
``json.dumps(..., allow_nan=False)`` as strict JSON. The exported
``json_default`` fallback applies the same mapping in its ndarray /
``as_dict()`` / dataclass / set branches (#192/#212), walking plain
containers and mapping keys nested inside those results, so direct
strict dumps of unsanitized values through it stay strict too. Two
encoder-native bypasses remain accepted bounds (#212): a bare
``np.float64`` and plain list/tuple/dict structures passed straight
to ``json.dumps`` never reach ``json_default`` at all -- the encoder
handles those types itself (``allow_nan=False`` raises on a nested
non-finite float); only ``sanitize()`` converts those first, as every
recorder path does. Cyclic containers (including cyclic dataclass /
``as_dict()`` results) and nesting deeper than
``_MAX_SANITIZE_DEPTH`` collapse to ``[REDACTED]`` instead of
recursing without bound (issues #154/#212).
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .. import settings

# settings is stdlib-only (math/os/dataclasses/pathlib), so importing it here
# cannot cycle. The provider key env name is read from
# settings.API_KEY_ENV at use time in _secret_values() (issue #117) rather
# than copied here, so renaming it there cannot silently diverge.
_EXTRA_SECRET_ENV_NAMES = ("OPENCODE_SESSION_ID",)
_SECRET_ENV_HINTS = (
    "API_KEY", "SECRET", "TOKEN", "PASSWORD", "AUTHORIZATION",
    "SESSION", "CREDENTIAL", "PRIVATE",
)
_REDACTED = "[REDACTED]"
# String stand-ins for non-finite floats (#153); also fixed points in
# usage-detail subtrees, where other string leaves redact whole.
_NON_FINITE_MARKERS = frozenset({"NaN", "Infinity", "-Infinity"})
# Recursion safety (issue #154): an ancestor-container cycle, or nesting
# deeper than this cap, collapses to _REDACTED -- the fail-safe truncation
# marker -- instead of raising RecursionError. The marker is a fixed point
# in both plain and usage-detail modes, so outputs stay idempotent.
_MAX_SANITIZE_DEPTH = 500

# Substring vocabulary is shared by structured keys and free text by
# design (issues #127/#32): lookalikes such as `authorship=`,
# `tokenizer=` and `secretary=` therefore redact in artifact copies --
# the same semantics the structured path has always had, kept so a
# credential substring inside a longer real key name cannot slip by.
_KEY_SUBSTRINGS = (
    "api_key", "apikey", "token", "secret", "auth", "session", "cookie",
    "password", "credential", "passwd", "private_key", "accesskey",
    "access_key", "signature",
)
# Digest parameter names whose `&param=value` continuation extends a
# scheme tail (#210), matched as whole `-`/`_`/camelCase components of
# the parameter name by _digest_param_is_secret (#215): `nonce` is
# credential material there, but the word alone is not a secret key
# elsewhere, so it is not a `_KEY_SUBSTRINGS` entry. Component matching
# (not substring) keeps benign boundaries intact: `&author=` /
# `&tokenizer=` do not qualify, while `&auth_token=` / `&cnonce=` /
# `&authToken=` do.
_DIGEST_SECRET_PARAM_WORDS = frozenset({
    "nonce", "token", "secret", "auth", "password", "authorization",
})
_EXACT_SECRET_KEYS = {"headers", "key"}
# Narrative/benign keys that contain a substring spuriously.
_BENIGN_KEYS = {"author", "authors", "authority"}
# Numeric usage counts are not credentials.
_TOKEN_COUNT_SUFFIX = "_tokens"
_TOKEN_DETAILS_SUFFIX = "_tokens_details"
_TOKEN_COUNT_KEYS = {"tokens", "token_count", "max_tokens"}

_BEARER_RE = re.compile(r"(?i)\bBearer\s+\S+")
# Bare `Basic <value>` fragments without an Authorization key (#212):
# unlike Bearer (a word that is almost always the scheme), "Basic" is
# common narrative, so the payload must pass a stricter shape gate
# (see _redact_bare_basic) before anything redacts.
_BARE_BASIC_RE = re.compile(
    r"(?i)\bBasic(\s+)"
    r"(\\?\"(?:[^\"\\]|\\[\s\S])*\\?\"|\\?'(?:[^'\\]|\\[\s\S])*\\?'|\[[^\]]*\]|[^\s\"',;&<>\[\]\)}]+)")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
# Bare "token <value>" in free text (e.g. exception messages). Bounded to
# credential-shaped values (contains a digit, '-'/'_'/'.', or is long) so
# narrative like "token count is 3" survives.
_TOKEN_VALUE_RE = re.compile(r"(?i)\b(token)(\s+)(\S+)")
_URL_PARAM_RE = re.compile(r"([?&])([A-Za-z0-9_.\-~]+)=([^&\s\"'<>]+)")
_NUMERIC_VALUE_RE = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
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
# Keys over 64 chars are not left fail-open (issue #133): the separate
# long-run rescue below (_redact_long_credential_assignments) redacts them
# with a single forward scan over maximal key runs instead of by enlarging
# this bound.
_CREDENTIAL_ASSIGNMENT_RE = re.compile(
    r"(?P<prefix>\\?[\"']?)"
    r"(?P<key>[A-Za-z][A-Za-z0-9_.\-~]{0,63})"
    r"(?P<kquote>\\?[\"']?)"
    r"(?P<sep>\s*[:=]\s*)"
    r"(?:(?P<vqopen>\\?\")(?P<vq>(?:[^\"\\]|\\(?!\"))*)(?P<vqclose>\\?\")"
    r"|(?P<vsopen>\\?')(?P<vs>(?:[^'\\]|\\(?!'))*)(?P<vsclose>\\?')"
    r"|(?P<vb>\[[^\s\"',;&<>\]\)}]+\])"
    r"|(?P<vu>[^\s\"',;&<>\[\]\)}]{1,64}))"
)
_NEXT_ASSIGN_SEP_RE = re.compile(r"[:=]")
_CREDENTIAL_ASSIGN_KEY_RE = re.compile(
    r"(?P<prefix>\\?[\"']?)"
    r"(?P<key>[A-Za-z][A-Za-z0-9_.\-~]{0,63})"
    r"(?P<kquote>\\?[\"']?)"
    r"\s*[:=]"
)
_UNQUOTED_VALUE_TAIL_RE = re.compile(r"[^\s\"',;&<>\[\]\)}]*")
# `&` tail extension (issue #127): an unquoted `=` value cut at `&` keeps
# leaking the tail (`password=abc&<tail>`). A following `&segment` with no
# `=` before the next delimiter is a value continuation, not a new URL
# parameter (`&ok=1` keeps its boundary), so a redacted `=` assignment
# extends over such segments. Space/comma/semicolon tails stay cut: they
# are narrative and JSON/cookie separators, indistinguishable from a
# continuation (accepted bound, solutions/32 §7).
_AMP_SEGMENT_RE = re.compile(r"[^\s\"',;&<>\[\]\)}=]+")
_BRACKETED_VALUE_RE = re.compile(r"\[(?P<value>[^\s\"',;&<>\]\)}]+)\]")
# Long-key rescue (issue #133): maximal key-char runs of 65+ chars, their
# separator, and quoted/unquoted values delimited exactly as in
# _CREDENTIAL_ASSIGNMENT_RE above.
_LONG_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.\-~]{64,}")
_LONG_KEY_SEP_RE = re.compile(r"\s*([:=])\s*")
_DOUBLE_QUOTED_VALUE_RE = re.compile(
    r"(?P<open>\\?\")(?P<value>(?:[^\"\\]|\\(?!\"))*)(?P<close>\\?\")")
_SINGLE_QUOTED_VALUE_RE = re.compile(
    r"(?P<open>\\?')(?P<value>(?:[^'\\]|\\(?!'))*)(?P<close>\\?')")
# Escape-aware quoted spans for Digest `&`-continuations (#228/#234):
# the same form the parameter regexes use, so an escaped quote inside
# a continuation value (`&nonce="ab\"<fake>"`) does not end the value
# early and strand the tail, and the optional-backslash delimiters
# (`\\?"...\\?"`) consume double-encoded (backslash-before-quote)
# spans (`&nonce=\"<fake>\"`) whole without letting a closing `\"`
# end the span early (content escapes consume `\"` as a pair unless
# it is the closer). The value helpers above stay escape-blind for
# their (double-encoded JSON) callers.
_ESCAPED_DOUBLE_QUOTED_RE = re.compile(r'\\?\"(?:[^\"\\]|\\[\s\S])*\\?\"')
_ESCAPED_SINGLE_QUOTED_RE = re.compile(r"\\?'(?:[^'\\]|\\[\s\S])*\\?'")
# Bracketed span for Digest parameter values (#228): the parameter
# regexes accept `\[[^\]]*\]` whole, so a continuation scan must skip
# to the closing bracket even when the contents carry `&`/`=`
# (`response=[x&ok=<fake>]`); _BRACKETED_VALUE_RE (assignment values)
# excludes those characters and would cut mid-value.
_BRACKETED_SPAN_RE = re.compile(r"\[[^\]]*\]")
_UNQUOTED_VALUE_RUN_RE = re.compile(r"[^\s\"',;&<>\[\]\)}]+")
_AUTHORIZATION_RE = re.compile(
    r"(?i)\b(?P<key>authorization)(?P<sep>\s*[:=]\s*)"
    # Multi-parameter Digest values (issue #127): the whole
    # `name=value` parameter list (quoted or bare values, comma/space
    # separated) is consumed as the payload, so a trailing
    # `response="<fake>"` cannot strand past the first token.
    # Semicolon separators and single-quoted/bracketed parameter
    # values are consumed whole too (#204 item 3).
    r"(?:(?P<dscheme>Digest)\s+"
    r"(?P<dparams>(?:[A-Za-z][A-Za-z0-9_-]*="
    r"(?:\\?\"(?:[^\"\\]|\\[\s\S])*\\?\"|\\?'(?:[^'\\]|\\[\s\S])*\\?'|\[[^\]]*\]|[^\s,;\"'<>\[\]\)}]+)"
    # `&param=value`/`&segment` continuations (#210) are folded into
    # each parameter iteration (including the first) so the params
    # loop stays the outermost consumer -- a separate trailing group
    # let the `value` alternative win by backtracking. Quoted
    # alternatives are escape-aware like the parameter values (#212).
    r"(?:&(?:\\?\"(?:[^\"\\]|\\[\s\S])*\\?\"|\\?'(?:[^'\\]|\\[\s\S])*\\?'|[^\s\"',;&<>\[\]\)}=]+"
    r"(?:=(?:\\?\"(?:[^\"\\]|\\[\s\S])*\\?\"|\\?'(?:[^'\\]|\\[\s\S])*\\?'|\[[^\]]*\]|[^\s\"',;&<>\[\]\)}]+))?))*"
    r"(?:\s*[,;]\s*|\s+)?)+)"
    r"|(?:(?P<scheme>[A-Za-z][A-Za-z0-9_-]*)\s+)?"
    # The [REDACTED] alternative keeps an already-redacted scheme+payload
    # (Authorization=Basic [REDACTED]) a fixed point instead of letting
    # the single-token `=` rule re-redact the scheme word on a re-pass.
    # Quoted payloads are escape-aware (#231, mirroring _SCHEME_TAIL_RE):
    # `Authorization: Basic "ab\"<fake>"` consumes whole instead of
    # failing the value alternative and stranding the secret.
    r"(?P<value>(?:\[REDACTED\]|\\?\"(?:[^\"\\]|\\[\s\S])*\\?\"|\\?'(?:[^'\\]|\\[\s\S])*\\?'|[^\s,;\"'<>\[\]\)}]+)))"
)
# Parameter tail after a `Digest` scheme word in a non-exact assignment
# (padded authorization keys, `token=Digest ...`; issue #181 extends the
# assignment scanner to consume it -- see _SCHEME_TAIL_RE there).
_DIGEST_PARAMS_TAIL_RE = re.compile(
    r"(?:(?:\s*[,;]\s*|\s+)[A-Za-z][A-Za-z0-9_-]*="
    r"(?:\\?\"(?:[^\"\\]|\\[\s\S])*\\?\"|\\?'(?:[^'\\]|\\[\s\S])*\\?'|\[[^\]]*\]|[^\s,;\"'<>\[\]\)}]+))+"
)
# Scheme is bounded (issue #124); username is delimiter-bounded only
# (issue #133): a username scan can only start after a <=32-char scheme
# plus the `://` anchor, and stops at the next `:/\s` delimiter, so
# email-shaped usernames over 64 chars redact without rescanning -- even
# a 500KB no-colon run is one linear scan (verified by timing probes).
# The username class also admits `@` (issue #181): last-`@` parsers read
# `user@corp.example.com:<fake>@h` as userinfo `user@corp.example.com`,
# so the scan must be able to cross the literal `@` to reach the
# `:`password separator. The password class likewise admits `@`
# (#204 item 1) and `:` (#211): it stops at the first `/`, `?`, or `#`
# after the password separator, so the greedy scan settles on the LAST `@` in the
# host segment (`user:pa@<fake>@h.test/p` redacts `pa@<fake>` whole) --
# the same last-`@` delimiter semantics, and a path/query `@`
# (`user:pass@h.test/p@x`) can never be reached because the password
# class cannot cross `/`. A port (`user@h:8080/path`, no trailing `@`)
# or a bare `user@h/` stays preserved because no `@` follows the
# password within the host segment. PINNED accepted bound (#216): a
# single-`@` merged-host form (`user:pa:ss@<fake>h.test/p`) redacts
# only the password segment -- the merged remainder is syntactically
# the host and stays (pinned in test_sanitize_issue216_pinned_bounds).
_URL_USERINFO_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9+.\-]{0,31}://[^\s/:\"'<>]+:)([^\s/\"'<>?#]+)(@)"
)
_USERINFO_TAIL_RE = re.compile(r"[^\s/:\"'<>]+:(?P<pw>[^\s/\"'<>?#]+)@")
_SCHEME_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-"
)
# Known Authorization scheme words whose payload a scheme-word tail
# consumes (issue #181). Any first word matching _SCHEME_WORD_RE is
# additionally treated as a (possibly custom) scheme word after
# authorization-prefixed keys (any separator, mirroring the exact-key
# Authorization rule) and after any secret key on the strong `=` anchor,
# plus on unquoted colons when the payload itself is credential-shaped
# (#203/#209 -- see _credential_assignment_replacement). Colon narrative
# with an unshaped payload (`token: expected ...`) stays preserved.
_AUTH_SCHEME_WORDS = frozenset({
    "basic", "bearer", "digest", "negotiate", "ntlm", "hmac", "mutual",
    "token", "aws4-hmac-sha256",
})
_SCHEME_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
# Quoted scheme payloads are escape-aware (#204 item 6, #212):
# `\"` inside the quotes does not end the payload, so
# `Basic "ab\"<fake>"` is consumed whole, including a
# backslash-newline escape (`\\[\s\S]`, not `\\.`). Digest quoted
# parameters use the same escape-aware form (#212). (The assignment
# quoted-value escaped-quote bound documented on
# _CREDENTIAL_ASSIGNMENT_RE is a separate path and stays as pinned.)
# Bare payloads stop at `,`/`;` (#204 item 4, accepted bound): they
# are list/cookie separators, consistent with the plain-value
# delimiter bound -- only immediate `&segment` continuations are
# consumed (see _extend_scheme_tail).
_SCHEME_TAIL_RE = re.compile(
    r"\s+(?P<payload>\\?\"(?:[^\"\\]|\\[\s\S])*\\?\"|\\?'(?:[^'\\]|\\[\s\S])*\\?'"
    r"|\[REDACTED\]|[^\s\"',;&<>\[\]\)}]+)"
)
# Credential path segments (issues #127): the credential word must be a
# whole `-`/`_`-separated component of the segment (exact, prefixed such
# as `x-token`, suffixed such as `reset-password`, or plural such as
# `tokens`), so `/x-token/<v>`, `/tokens/<v>` and `/reset-password/<v>`
# redact while substring lookalikes (`/design/`, `/signal/`,
# `/tokenizer/`) survive -- the §2.7 anti-substring stance, extended to
# compound segments only.
_CREDENTIAL_PATH_RE = re.compile(
    r"(?i)/((?:[A-Za-z0-9]+[-_])*(?:api[-_]?key|apikey|credentials?|tokens?|"
    r"secrets?|signature|token|secret|session|password|passwd|sig|reset)"
    r"(?:[-_][A-Za-z0-9]+)*)/([^\s/\"'<>?#\[\]\)},;]+)"
)


# Exact allowlist of non-secret desktop/session metadata environment variables
# whose names happen to contain hints like SESSION (e.g. XDG_SESSION_CLASS=user
# on stock systemd desktops). Using an exact set rather than blanket prefixes
# ensures real secrets such as XDG_API_KEY or QT_SECRET_TOKEN are still redacted.
_NON_SECRET_ENV_NAMES = frozenset({
    "XDG_SESSION_CLASS",
    "XDG_SESSION_TYPE",
    "XDG_SESSION_DESKTOP",
    "XDG_SESSION_ID",
    "XDG_SESSION_PATH",
    "XDG_CURRENT_DESKTOP",
    "XDG_SEAT",
    "XDG_SEAT_PATH",
    "XDG_VTNR",
    "DESKTOP_SESSION",
    "GDMSESSION",
    "DBUS_SESSION_BUS_ADDRESS",
    "DBUS_SESSION_BUS_PID",
    "KDE_SESSION_UID",
    "SESSION_MANAGER",
    "SESSION_TYPE",
    "XSESSION_ICON",
    "CINNAMON_SESSION_ID",
    "MATE_DESKTOP_SESSION_ID",
    "GNOME_DESKTOP_SESSION_ID",
    "TERM_SESSION_ID",
    "SHELL_SESSION_ID",
})


def _secret_values() -> list[str]:
    # Derived at use time (issue #117), mirroring session.py: a renamed
    # settings.API_KEY_ENV with no credential hint substring (e.g.
    # MY_PROVIDER_KEY) is still collected by name.
    secret_env_names = {settings.API_KEY_ENV, *_EXTRA_SECRET_ENV_NAMES}
    values: set[str] = set()
    for name, value in os.environ.items():
        if not value or len(value) < 4:
            continue
        if name in secret_env_names:
            values.add(value)
            continue
        upper = name.upper()
        if upper in _NON_SECRET_ENV_NAMES:
            continue
        if any(hint in upper for hint in _SECRET_ENV_HINTS):
            values.add(value)
    return sorted(values, key=len, reverse=True)


def _normalize_key(key: Any) -> str:
    return re.sub(r"[-.\s]", "_", str(key).lower())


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
    # NumPy integer/floating scalars keep the token-count carve-out
    # too (#193; np.float64 already passed as a float subclass, but
    # np.int64/np.float32 did not, so they redacted instead of keeping
    # or marker-mapping like every other numeric position). Bools
    # (incl. np.bool_) never count.
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        return False
    return _is_token_count_name(normalized)


def _is_tokens_details_key(normalized: str) -> bool:
    return normalized == "tokens_details" or normalized.endswith(_TOKEN_DETAILS_SUFFIX)


def _is_credential_shaped(value: str) -> bool:
    # Bound for unquoted-colon assignments and single-token Authorization
    # values, so narrative like "token: expected ..." survives. (The bare
    # "token <value>" rule above keeps its own looser bound, as before.)
    # Issue #127: a short mixed letter+digit value (`password: hunter2`)
    # is credential-shaped even below 8 chars, while the pure-alpha
    # short-colon bound stays preserved by design (`token: abc`,
    # `secret: xyz`, `token: abcdefgh` -- indistinguishable from the
    # `token: expected ...` narrative carve-out; solutions/32 §2.2.3/§7).
    if len(value) >= 12:
        return True
    if len(value) >= 8 and (
        any(ch.isdigit() for ch in value) or any(c in value for c in "-_./+=")
    ):
        return True
    return len(value) >= 4 and any(ch.isdigit() for ch in value) \
        and any(ch.isalpha() for ch in value)


def _scheme_word_shape_ok(word: str) -> bool:
    """Alphanumeric scheme-word shape for the #209 widening.

    True when the word is short (<= 12 chars, auth-scheme name scale:
    `OAuth2`, `MAC-HMAC`, `Custom2x`, `MAC_OAuth`) and its first
    non-alphabetic character (digit/`-`/`_`) sits at index >= 3, with
    no digit run of 4+ anywhere (`abc12345678`, `MAC-123456`,
    `abc_123456`, and mid-word `abc1234x` all stay plain values --
    issue #214: the bound is evaluated regardless of which character
    is the first non-alpha, not only for an all-digit remainder).
    Purely alphabetic words return True (unchanged path, any length).
    Longer digit/hyphen-bearing values (a planted secret used as the
    value itself) are not scheme words and keep the plain-value path.
    The length/index bounds are the pinned accepted remainder of
    issue #216 (`CustomScheme1`, `Ab1` strand their payloads).
    """
    if word.isalpha():
        return True
    if len(word) > 12:
        return False
    first_non_alpha = next(
        (i for i, char in enumerate(word) if not char.isalpha()), None)
    if first_non_alpha is not None and first_non_alpha < 3:
        return False
    run = 0
    for char in word:
        run = run + 1 if char.isdigit() else 0
        if run >= 4:
            return False
    return True


def _scheme_payload_is_shaped(payload: str) -> bool:
    """Credential-shaped check for a scheme-tail payload (#203).

    Surrounding matching quotes are stripped first, so a quoted
    payload (`token: Custom "<fake>"`) is judged on its contents.
    """
    if len(payload) >= 2 and payload[0] in "\"'" and payload[-1] == payload[0]:
        payload = payload[1:-1]
    return _is_credential_shaped(payload)


def _redact_url_params(text: str) -> str:
    def replace(match: re.Match) -> str:
        param = match.group(2)
        # Numeric token counts keep the structured-path carve-out in URL
        # form too (`?total_tokens=1e5`, issue #127).
        if _is_token_count_name(_normalize_key(param)) \
                and _NUMERIC_VALUE_RE.fullmatch(match.group(3)):
            return match.group(0)
        if _key_is_secret(param):
            return f"{match.group(1)}{param}={_REDACTED}"
        return match.group(0)
    return _URL_PARAM_RE.sub(replace, text)


def _bare_basic_payload_is_shaped(payload: str) -> bool:
    """Stricter shape gate for a bare ``Basic`` payload (#212).

    Surrounding quotes/brackets are stripped; the pure-length tier of
    ``_is_credential_shaped`` is deliberately absent, so a long pure-
    alpha narrative word after "Basic" (``Basic authentication ...``)
    survives while credential-shaped tokens (mixed alnum, or carrying
    ``-_./+=``) redact. A pure-alpha token of any length is the pinned
    accepted remainder -- indistinguishable from narrative.
    """
    if len(payload) >= 2 and (
        (payload[0] == '"' and payload[-1] == '"')
        or (payload[0] == "'" and payload[-1] == "'")
        or (payload[0] == "[" and payload[-1] == "]")
    ):
        payload = payload[1:-1]
    core = payload.rstrip(".")
    if len(core) >= 8 and (
        any(ch.isdigit() for ch in core) or any(c in core for c in "-_./+=")
    ):
        return True
    return len(core) >= 4 and any(ch.isdigit() for ch in core) \
        and any(ch.isalpha() for ch in core)


def _redact_bare_basic(match: re.Match) -> str:
    if _bare_basic_payload_is_shaped(match.group(2)):
        return f"Basic{match.group(1)}{_REDACTED}"
    return match.group(0)


def _redact_bare_token(match: re.Match) -> str:
    value = match.group(3)
    if any(ch.isdigit() for ch in value) or any(c in value for c in "-_.") or len(value) >= 12:
        return f"{match.group(1)}{match.group(2)}{_REDACTED}"
    return match.group(0)


def _digest_param_is_secret(name: str) -> bool:
    """Whole-component secret check for a Digest ``&param`` name (#215).

    The name is split on ``-``/``_`` and lower-to-upper camelCase
    boundaries, lowercased, and matched component-wise against
    ``_DIGEST_SECRET_PARAM_WORDS`` -- so ``author``/``tokenizer``
    (substring lookalikes) do not qualify while ``nonce``,
    ``auth_token``, ``authToken``, and the Digest-native ``cnonce``
    do. Used by every scanner that extends over ``&param=value``
    continuations, so exact-key and assignment forms agree.
    """
    if name.lower() == "cnonce":
        return True
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name)
    return any(
        part.lower() in _DIGEST_SECRET_PARAM_WORDS
        for part in re.split(r"[-_]", spaced) if part
    )


def _extend_scheme_tail(text: str, end: int) -> int:
    """Extend a scheme payload over immediate ``&segment`` continuations.

    A following ``&segment`` with no ``=`` before the next delimiter is
    a payload continuation, not a new URL parameter (``&ok=1`` keeps
    its boundary). Applies regardless of the assignment separator
    (#204 item 5: the rescue scanner's colon form leaked ``&tail``
    because the extension was ``=``-only there, and the primary
    scanner's colon form likewise). ``,``/``;`` continuations are NOT
    consumed -- accepted bound, see _SCHEME_TAIL_RE.

    ``&param=value`` continuations inside a ``Digest`` parameter list
    whose parameter is secret-shaped (``&nonce=<fake>``) are consumed
    whole too (#210): the param name follows the Digest grammar, so
    only `=`-joined values under a whole-component secret param name
    (``_digest_param_is_secret``, #215) extend, keeping ``&ok=1`` /
    ``&author=<v>`` boundaries intact elsewhere. A quoted or
    bracketed bare segment (``&"<fake>"``) extends over its quotes,
    like the explicit parameter forms. Quoted continuations match
    escape-aware (#228), so ``&nonce="ab\\"<fake>"`` consumes whole.
    """
    while end < len(text) and text[end] == "&":
        quoted = (
            _ESCAPED_DOUBLE_QUOTED_RE.match(text, end + 1)
            or _ESCAPED_SINGLE_QUOTED_RE.match(text, end + 1)
        )
        if quoted is not None:
            end = quoted.end()
            continue
        segment = _AMP_SEGMENT_RE.match(text, end + 1)
        if segment is None:
            break
        if segment.end() < len(text) and text[segment.end()] == "=":
            value_start = segment.end() + 1
            value_match = (
                _ESCAPED_DOUBLE_QUOTED_RE.match(text, value_start)
                or _ESCAPED_SINGLE_QUOTED_RE.match(text, value_start)
                or _BRACKETED_SPAN_RE.match(text, value_start)
                or _UNQUOTED_VALUE_RUN_RE.match(text, value_start)
            )
            if (
                value_match is None
                or not _digest_param_is_secret(segment.group(0))
            ):
                break
            end = value_match.end()
            continue
        end = segment.end()
    return end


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
    bracketed = False
    if match.group("vq") is not None:
        value = match.group("vq")
        open_delim, close_delim, quoted = match.group("vqopen"), match.group("vqclose"), True
    elif match.group("vs") is not None:
        value = match.group("vs")
        open_delim, close_delim, quoted = match.group("vsopen"), match.group("vsclose"), True
    elif match.group("vb") is not None:
        # Bracketed value (`token=[<fake>]`, issue #127): the marker
        # itself carries the brackets, so `[REDACTED]` output
        # re-matches and reproduces itself (idempotent).
        value = match.group("vb")[1:-1]
        open_delim, close_delim, quoted, bracketed = "", "", False, True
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
    if not quoted and not bracketed and len(value) == 64:
        tail = _UNQUOTED_VALUE_TAIL_RE.match(text, match.end())
        if tail is not None and tail.end() > match.end():
            effective_end = tail.end()
            full_value = value + tail.group(0)
    # Numeric token counts in stringified usage stay, mirroring the
    # structured path; bare token=42 / password=1234 are not carved out.
    if _is_token_count_name(normalized) and _NUMERIC_VALUE_RE.fullmatch(full_value):
        return None, effective_end
    sep = match.group("sep")
    if not quoted and not bracketed:
        # Scheme-word payload tails (issues #181/#203/#209): a known auth
        # scheme word, or any scheme-shaped first word treated as
        # a (possibly custom, e.g. MAC/OAuth2/MAC-HMAC) scheme word,
        # followed by its payload consumes the payload instead of
        # stranding it (`token=Basic <fake>`,
        # `authorizationaaa=Basic <fake>`, `api_key=MAC <fake>`). The
        # scheme word is preserved, mirroring _redact_authorization,
        # and an already-redacted payload reproduces verbatim
        # (idempotent). Digest parameter lists are consumed whole.
        # Unknown scheme words are consumed unconditionally after
        # authorization-prefixed keys and on the strong `=` anchor
        # (accepted narrative cost: `token=Hello world` redacts
        # `world`); on an unquoted colon they are consumed only when
        # the payload is credential-shaped, so colon narrative
        # (`token: expected a move action`) stays preserved.
        if full_value.lower() == "digest":
            params = _DIGEST_PARAMS_TAIL_RE.match(text, effective_end)
            if params is not None:
                # Extend over `&segment` continuations (#210), exactly
                # like the rescue scanner, so the output is already a
                # fixed point instead of stranding the tail for pass 2.
                return (
                    f"{match.group('prefix')}{key}{match.group('kquote')}{sep}"
                    f"{full_value} {_REDACTED}",
                    _extend_scheme_tail(text, params.end()),
                )
        known_scheme = full_value.lower() in _AUTH_SCHEME_WORDS
        # Scheme-shaped first word (#209): alphanumeric/`-`/`_` schemes
        # such as `OAuth2` and `MAC-HMAC` consume their payloads under
        # the same anchor/shape conditions as alphabetic schemes (see
        # _scheme_word_shape_ok for the widening limits).
        scheme_word = _SCHEME_WORD_RE.fullmatch(full_value) is not None \
            and (full_value.isalpha()
                 or _scheme_word_shape_ok(full_value))
        if known_scheme or scheme_word:
            tail = _SCHEME_TAIL_RE.match(text, effective_end)
            # Fixed point: an already-redacted payload after an
            # (unquoted) colon must not fall through to the generic
            # colon rule below, which treats the scheme word itself as
            # the value when it happens to be credential-shaped
            # (`OAuth2` carries a digit; `MAC` does not) and would
            # re-redact it on a second pass.
            if tail is not None and tail.group("payload") == _REDACTED \
                    and "=" not in sep:
                return None, key_end
            if tail is not None and (
                known_scheme
                or normalized.startswith("authorization")
                or "=" in sep
                or _scheme_payload_is_shaped(tail.group("payload"))
            ):
                tail_end = _extend_scheme_tail(text, tail.end())
                return (
                    f"{match.group('prefix')}{key}{match.group('kquote')}{sep}"
                    f"{full_value} {_REDACTED}",
                    tail_end,
                )
    # Strong anchors (`=` separator, quoted value) redact any non-empty
    # value; an unquoted colon needs a hyphenated header name or a
    # credential-shaped value (the bounded candidate already decides
    # shapedness: 64 chars is past the >=12 bound).
    if "=" not in sep and not quoted and "-" not in key \
            and not _is_credential_shaped(full_value):
        return None, key_end
    if not quoted and not bracketed and "=" in sep:
        # Extend over `&segment` continuations with no following `=`
        # (see _AMP_SEGMENT_RE); `&name=value` boundaries stay intact.
        while effective_end < len(text) and text[effective_end] == "&":
            segment = _AMP_SEGMENT_RE.match(text, effective_end + 1)
            if segment is None or (
                segment.end() < len(text) and text[segment.end()] == "="
            ):
                break
            effective_end = segment.end()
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
        sep_match = _NEXT_ASSIGN_SEP_RE.search(text, cursor)
        if sep_match is None:
            break
        # Back up past any whitespace before ':'/'=' and up to the max
        # prefix(2) + key(64) + kquote(2) = 68 chars so no valid match
        # ending at sep_match can be skipped.
        sep_pos = sep_match.start()
        scan_start = sep_pos
        while scan_start > cursor and text[scan_start - 1].isspace():
            scan_start -= 1
        scan_start = max(cursor, scan_start - 68)
        key_match = _CREDENTIAL_ASSIGN_KEY_RE.search(text, scan_start, sep_pos + 1)
        if key_match is None:
            cursor = sep_pos + 1
            continue
        match = _CREDENTIAL_ASSIGNMENT_RE.match(text, key_match.start())
        if match is None:
            cursor = sep_pos + 1
            continue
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
    return _redact_long_credential_assignments("".join(parts))


def _redact_long_credential_assignments(text: str) -> str:
    """Redact values of >64-char secret keys the bounded scanner misses (#133).

    A token-prefixed long key (``token`` + 60 chars + ``=...``) has no
    64-char match start that both fits the bound and contains the secret
    substring, so the bounded scanner passes it through. This rescue makes
    one forward search for maximal key runs of 65+ chars -- each run is
    examined once, the cursor never moves backwards, and values are taken
    to the same delimiter bounds as the primary scanner -- so long
    unspaced tokens and dense separators stay linear (no per-separator
    backward rescan). Gates mirror _credential_assignment_replacement:
    secret-shaped key, non-empty value, numeric token-count carve-out,
    and unquoted-colon shaping. (An exact ``authorization`` key is 13
    chars, so its deferral to the Authorization rule needs no analogue
    here at 65+ chars; padded authorization keys do get the scheme-word
    tail analogue below, mirroring the primary scanner -- issue #181.)
    """
    parts: list[str] = []
    copied_until = 0
    cursor = 0
    length = len(text)
    while True:
        match = _LONG_KEY_RE.search(text, cursor)
        if match is None:
            break
        key = match.group(0)
        key_end = match.end()
        cursor = key_end
        if not _key_is_secret(key):
            continue
        pos = key_end
        if pos < length and text[pos] == "\\":
            pos += 1
        if pos < length and text[pos] in "\"'":
            pos += 1
        sep_match = _LONG_KEY_SEP_RE.match(text, pos)
        if sep_match is None:
            continue
        sep = sep_match.group(1)
        value_start = sep_match.end()
        quoted_match = (
            _DOUBLE_QUOTED_VALUE_RE.match(text, value_start)
            or _SINGLE_QUOTED_VALUE_RE.match(text, value_start)
        )
        bracketed = False
        if quoted_match is not None:
            value = quoted_match.group("value")
            content_start = quoted_match.start("value")
            close_delim = quoted_match.group("close")
            effective_end = quoted_match.end()
            quoted = True
        elif (bracket_match := _BRACKETED_VALUE_RE.match(text, value_start)) is not None:
            value = bracket_match.group("value")
            content_start = value_start
            close_delim = ""
            effective_end = bracket_match.end()
            quoted = False
            bracketed = True
        else:
            value_match = _UNQUOTED_VALUE_RUN_RE.match(text, value_start)
            if value_match is None:
                continue
            value = value_match.group(0)
            content_start = value_start
            close_delim = ""
            effective_end = value_match.end()
            quoted = False
        if not value:
            continue
        normalized = _normalize_key(key)
        if _is_token_count_name(normalized) and _NUMERIC_VALUE_RE.fullmatch(value):
            cursor = effective_end
            continue
        if not quoted and not bracketed:
            # Scheme-word payload tails, mirroring the primary scanner
            # (issues #181/#203/#209): preserved scheme word, payload
            # consumed -- known schemes anywhere, unknown scheme-shaped
            # words after authorization-prefixed keys, on `=` anchors,
            # or on colons with a credential-shaped payload.
            scheme_tail_end = None
            if value.lower() == "digest":
                params = _DIGEST_PARAMS_TAIL_RE.match(text, effective_end)
                if params is not None:
                    scheme_tail_end = params.end()
            known_scheme = value.lower() in _AUTH_SCHEME_WORDS
            scheme_word = _SCHEME_WORD_RE.fullmatch(value) is not None \
                and (value.isalpha() or _scheme_word_shape_ok(value))
            if scheme_tail_end is None and (known_scheme or scheme_word):
                tail = _SCHEME_TAIL_RE.match(text, effective_end)
                # Fixed point on already-redacted payloads (#209
                # review-followup), mirroring the primary scanner: on a
                # colon preserve verbatim (skip the generic colon rule,
                # which would re-redact a credential-shaped scheme word).
                if tail is not None and tail.group("payload") == _REDACTED \
                        and sep != "=":
                    continue
                if tail is not None and (
                    known_scheme
                    or normalized.startswith("authorization")
                    or sep == "="
                    or _scheme_payload_is_shaped(tail.group("payload"))
                ):
                    scheme_tail_end = tail.end()
            if scheme_tail_end is not None:
                scheme_tail_end = _extend_scheme_tail(text, scheme_tail_end)
            if scheme_tail_end is not None:
                parts.append(text[copied_until:content_start])
                parts.append(value)
                parts.append(" ")
                parts.append(_REDACTED)
                copied_until = scheme_tail_end
                cursor = scheme_tail_end
                continue
        if sep == ":" and not quoted and "-" not in key \
                and not _is_credential_shaped(value):
            continue
        if not quoted and not bracketed and sep == "=":
            # `&segment` continuation extension, mirroring the primary
            # scanner (issue #127; see _AMP_SEGMENT_RE).
            while effective_end < length and text[effective_end] == "&":
                segment = _AMP_SEGMENT_RE.match(text, effective_end + 1)
                if segment is None or (
                    segment.end() < length and text[segment.end()] == "="
                ):
                    break
                effective_end = segment.end()
        parts.append(text[copied_until:content_start])
        parts.append(_REDACTED)
        parts.append(close_delim)
        copied_until = effective_end
        cursor = effective_end
    parts.append(text[copied_until:])
    return "".join(parts)


def _digest_amp_cut(text: str, start: int, end: int) -> int | None:
    """First non-secret ``&param=value`` continuation in a Digest match (#215).

    Mirrors ``_extend_scheme_tail`` over the already-matched exact-key
    Digest parameters: bare ``&segment`` and quoted continuations and
    whole-component secret ``&param=value`` forms are payload (skip
    past their values); the first ``&param`` whose name is not
    secret-shaped (``&ok=1``, ``&state=ok``, ``&author=<v>``) is the
    cut point, returned so the caller can preserve it and everything
    after it verbatim instead of dropping it (the #210 folding regex
    is ungated by param name). ``None`` when every continuation is
    payload.

    Quote-aware (#228): the scan is sequential and skips escape-aware
    quoted spans and bracketed values whole, so an ``&`` inside a
    quoted parameter value (``response="x&ok=<fake>"``) is payload,
    never a cut point -- only an ``&`` outside any span can cut.
    """
    pos = start
    while pos < end:
        char = text[pos]
        if char in "\"'":
            quoted_re = (_ESCAPED_DOUBLE_QUOTED_RE if char == '"'
                         else _ESCAPED_SINGLE_QUOTED_RE)
            quoted = quoted_re.match(text, pos)
            pos = quoted.end() if quoted is not None else pos + 1
            continue
        if char == "[":
            bracketed = _BRACKETED_SPAN_RE.match(text, pos)
            pos = bracketed.end() if bracketed is not None else pos + 1
            continue
        if char == "&":
            segment = _AMP_SEGMENT_RE.match(text, pos + 1)
            if segment is None:
                return None
            if segment.end() < len(text) and text[segment.end()] == "=":
                if not _digest_param_is_secret(segment.group(0)):
                    return pos
                value_match = (
                    _ESCAPED_DOUBLE_QUOTED_RE.match(text, segment.end() + 1)
                    or _ESCAPED_SINGLE_QUOTED_RE.match(text, segment.end() + 1)
                    or _BRACKETED_SPAN_RE.match(text, segment.end() + 1)
                    or _UNQUOTED_VALUE_RUN_RE.match(text, segment.end() + 1)
                )
                if value_match is None:
                    return pos
                pos = value_match.end()
                continue
            pos = segment.end()
            continue
        pos += 1
    return None


def _redact_authorization(match: re.Match) -> str:
    if match.group("dscheme") is not None:
        cut = _digest_amp_cut(
            match.string, match.start("dparams"), match.end("dparams"))
        suffix = match.string[cut:match.end()] if cut is not None else ""
        return f"{match.group('key')}{match.group('sep')}" \
            f"{match.group('dscheme')} {_REDACTED}{suffix}"
    scheme, value = match.group("scheme"), match.group("value")
    if scheme is not None:
        return f"{match.group('key')}{match.group('sep')}{scheme} {_REDACTED}"
    if "=" in match.group("sep") or _is_credential_shaped(value):
        return f"{match.group('key')}{match.group('sep')}{_REDACTED}"
    return match.group(0)


def _redact_long_scheme_userinfo(text: str) -> str:
    """Redact userinfo passwords under >32-char schemes (issue #181).

    The bounded userinfo regex can start a <=32-char scheme match inside
    a long scheme only when a letter sits in its final 32 chars; a
    digit-heavy scheme (``a111...://user:<fake>@h/``) has none and leaks.
    This rescue locates ``://`` literals with ``str.find`` (linear,
    C-speed) and walks back over the scheme run -- runs ending at
    distinct ``://`` anchors are disjoint because the anchor's ``/``
    delimits them, so total work stays linear even on adversarial
    500KB inputs -- then matches the userinfo tail forward. Schemes of
    <=32 chars are left to the primary regex, which runs first.

    Digit-starting scheme runs (``1a111...://...``) are an accepted
    bound (#204 item 2, pinned in tests): they are not valid RFC 3986
    schemes (which must start with ALPHA), and the primary regex
    imposes the same alphabetic start at every length.
    """
    parts: list[str] = []
    copied_until = 0
    cursor = 0
    while True:
        idx = text.find("://", cursor)
        if idx < 0:
            break
        cursor = idx + 3
        start = idx
        while start > 0 and text[start - 1] in _SCHEME_CHARS:
            start -= 1
        if idx - start <= 32 or not text[start].isalpha():
            continue
        tail = _USERINFO_TAIL_RE.match(text, idx + 3)
        if tail is None:
            continue
        pw_start, pw_end = tail.span("pw")
        parts.append(text[copied_until:pw_start])
        parts.append(_REDACTED)
        copied_until = pw_end
        cursor = pw_end
    parts.append(text[copied_until:])
    return "".join(parts)


def _redact_url_userinfo(match: re.Match) -> str:
    return f"{match.group(1)}{_REDACTED}{match.group(3)}"


def _redact_credential_path(match: re.Match) -> str:
    return f"/{match.group(1)}/{_REDACTED}"


def redact_text(text: str) -> str:
    for secret in _secret_values():
        text = text.replace(secret, _REDACTED)
    if "://" in text:
        text = _URL_USERINFO_RE.sub(_redact_url_userinfo, text)
        text = _redact_long_scheme_userinfo(text)
    text = _redact_credential_assignments(text)
    text = _AUTHORIZATION_RE.sub(_redact_authorization, text)
    text = _BEARER_RE.sub(f"Bearer {_REDACTED}", text)
    text = _BARE_BASIC_RE.sub(_redact_bare_basic, text)
    text = _SK_RE.sub(_REDACTED, text)
    text = _TOKEN_VALUE_RE.sub(_redact_bare_token, text)
    text = _redact_url_params(text)
    return _CREDENTIAL_PATH_RE.sub(_redact_credential_path, text)


def _finite_float_or_marker(value: float) -> Any:
    """Finite floats unchanged; non-finite floats as string markers.

    Local mirror of ``intent._strict_json_safe`` (PR #71, issue #85):
    ``run_logging`` is domain-independent and must not import intent
    code (see ``run_logging/__init__.py``), so the marker spelling is
    duplicated here (#153) -- keep the two in sync.
    """
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


def _sanitize_usage_detail(
    value: Any, _seen: set[int] | None = None, _depth: int = 0,
) -> Any:
    """Counts-only recursion below a usage-detail root (issue #33).

    Stricter than ``sanitize``: below a root only non-bool numeric and
    ``None`` leaves survive (plus key names that are not secret-shaped);
    non-finite floats survive only as marker strings (#153) and those
    markers are themselves fixed points. Secret-shaped keys redact
    whole at any depth, and every other leaf (string, bool, bytes,
    Path, object) redacts whole. Outputs are fixed points, so
    double-sanitize writer paths stay idempotent.

    Cycle/depth safety (issue #154, parity with ``sanitize``): ``_seen``
    holds ids of ancestor containers only (removed on branch exit, so
    shared sibling substructures sanitize normally); re-encountering an
    ancestor, or exceeding ``_MAX_SANITIZE_DEPTH``, collapses to
    ``_REDACTED`` instead of recursing without bound.
    """
    if _depth > _MAX_SANITIZE_DEPTH:
        return _REDACTED
    if _seen is None:
        _seen = set()
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            cleaned = {}
            for key, item in value.items():
                key_text = redact_text(str(key))
                normalized = _normalize_key(key)
                if _key_is_secret(key) and not _is_token_count_name(normalized) \
                        and not _is_tokens_details_key(normalized):
                    cleaned[key_text] = _REDACTED
                else:
                    cleaned[key_text] = _sanitize_usage_detail(item, _seen, _depth + 1)
            return cleaned
        finally:
            _seen.discard(marker)
    if isinstance(value, (list, tuple)):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return [_sanitize_usage_detail(item, _seen, _depth + 1) for item in value]
        finally:
            _seen.discard(marker)
    if isinstance(value, np.ndarray):
        return _sanitize_usage_detail(value.tolist(), _seen, _depth + 1)
    if isinstance(value, np.generic):
        return _sanitize_usage_detail(value.item(), _seen, _depth + 1)
    if value is None or (
        isinstance(value, (int, float)) and not isinstance(value, bool)
    ):
        return _finite_float_or_marker(value) if isinstance(value, float) else value
    if isinstance(value, str) and value in _NON_FINITE_MARKERS:
        return value
    return _REDACTED


def sanitize(
    value: Any, _seen: set[int] | None = None, _depth: int = 0,
) -> Any:
    """Return a JSON-safe copy with credential material redacted.

    Cycle/depth safety (issue #154): ``_seen`` holds ids of ancestor
    containers only (removed on branch exit, so shared sibling
    substructures sanitize normally each time); re-encountering an
    ancestor, or exceeding ``_MAX_SANITIZE_DEPTH``, collapses to
    ``_REDACTED`` instead of raising ``RecursionError``.
    """
    if _depth > _MAX_SANITIZE_DEPTH:
        return _REDACTED
    if _seen is None:
        _seen = set()
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            cleaned = {}
            for key, item in value.items():
                key_text = redact_text(str(key))
                normalized = _normalize_key(key)
                # Absence is not a secret: a None token-count field (never-seen
                # usage total) stays None instead of becoming "[REDACTED]".
                # The same applies to None usage-detail fields (issue #33).
                # Non-finite marker strings (#153) stay for the same reason:
                # a first pass turned a NaN token count into "NaN", and the
                # numeric-only bypass below would redact it on re-sanitize.
                is_token_count = _is_token_count_name(normalized)
                is_detail_name = _is_tokens_details_key(normalized)
                if item is None and (is_token_count or is_detail_name):
                    cleaned[key_text] = None
                elif isinstance(item, str) and item in _NON_FINITE_MARKERS \
                        and (is_token_count or is_detail_name):
                    cleaned[key_text] = item
                elif isinstance(item, Mapping) and (
                    is_detail_name or normalized == "tokens"
                ):
                    # Known usage-detail root: recurse counts-only instead of
                    # wholesale-redacting the breakdown (issue #33). The
                    # ancestor set/depth carry across the transition so a
                    # detail subtree looping back to a plain ancestor still
                    # collapses (#154).
                    cleaned[key_text] = _sanitize_usage_detail(item, _seen, _depth + 1)
                elif _key_is_secret(key) and not _is_token_count_key(normalized, item):
                    cleaned[key_text] = _REDACTED
                else:
                    cleaned[key_text] = sanitize(item, _seen, _depth + 1)
            return cleaned
        finally:
            _seen.discard(marker)
    if isinstance(value, (list, tuple)):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return [sanitize(item, _seen, _depth + 1) for item in value]
        finally:
            _seen.discard(marker)
    if is_dataclass(value) and not isinstance(value, type):
        # Hand the raw field mapping to the mapping branch instead of
        # dataclasses.asdict(): asdict recurses into nested dataclasses
        # itself, so a self-referential dataclass would exhaust the stack
        # before sanitize could apply the cycle guard. Routing through
        # the mapping branch preserves its secret-key/detail-root gates
        # for field names exactly as the old asdict-then-sanitize path did.
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return sanitize(
                {field.name: getattr(value, field.name) for field in fields(value)},
                _seen, _depth + 1)
        finally:
            _seen.discard(marker)
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist(), _seen, _depth + 1)
    if isinstance(value, np.generic):
        return sanitize(value.item(), _seen, _depth + 1)
    if isinstance(value, Path):
        return redact_text(str(value))
    if isinstance(value, str):
        return redact_text(value)
    if value is None or isinstance(value, (bool, int, float)):
        # Same non-finite guard as the detail recursion (#153): the
        # pre-existing generic keep preserved NaN/±Inf as floats, which
        # the recorder then emitted as non-strict JSON tokens.
        return _finite_float_or_marker(value) if isinstance(value, float) else value
    if isinstance(value, BaseException):
        return redact_text(str(value))
    if hasattr(value, "__dict__"):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return sanitize(vars(value), _seen, _depth + 1)
        finally:
            _seen.discard(marker)
    return redact_text(str(value))


def _strict_json_key(key: Any, _seen: set[int], _depth: int) -> Any:
    """JSON-safe form of a mapping key inside a ``json_default`` result (#212).

    Valid JSON key types (``str``/``int``/finite ``float``/``bool``/
    ``None``) pass through; non-finite floats become their marker
    strings and numpy scalar keys unwrap (``np.int64(5)`` -> ``5``,
    the encoder otherwise raises ``TypeError``/``ValueError`` on
    them). Any other key type is walked and, if the walk does not
    yield a scalar key, stringified. Key collisions after mapping
    (e.g. ``inf`` and ``"Infinity"``) collapse last-wins, matching
    dict construction.
    """
    if isinstance(key, str):
        return key
    if key is None or isinstance(key, (bool, int)):
        return key
    if isinstance(key, float):
        return _finite_float_or_marker(key)
    if isinstance(key, np.generic):
        return _strict_json_key(key.item(), _seen, _depth + 1)
    if isinstance(key, Path):
        return str(key)
    walked = _strict_json_safe(key, _seen, _depth + 1)
    if walked is None or isinstance(walked, (str, int, float, bool)):
        return walked
    return str(walked)


def _strict_json_safe(
    value: Any, _seen: set[int] | None = None, _depth: int = 0,
) -> Any:
    """Marker-map non-finite floats anywhere in a ``json_default`` result.

    The encoder only calls ``json_default`` for the outermost unknown
    object; floats nested inside the returned structure are encoded
    natively (``allow_nan=True`` would emit ``NaN``/``Infinity`` tokens,
    ``allow_nan=False`` would raise), so the ndarray / ``as_dict()`` /
    dataclass / set branches must map them before returning (#192).
    Plain containers and mapping keys nested in those results are
    walked too (#212). Finite values pass through unchanged and
    container shapes follow the encoder (tuples/sets become lists).

    Cycle/depth safety (#154 parity, #212): ``_seen`` holds ids of
    ancestor containers/objects only (removed on branch exit), so a
    cyclic dataclass, self-referential ``as_dict()`` result, or
    cyclic plain container collapses to ``[REDACTED]`` at the repeat
    point instead of recursing to ``RecursionError``; nesting past
    ``_MAX_SANITIZE_DEPTH`` collapses the same way.
    """
    if _depth > _MAX_SANITIZE_DEPTH:
        return _REDACTED
    if _seen is None:
        _seen = set()
    if isinstance(value, float):
        # Covers np.float64 leaves nested in a returned structure; a
        # bare top-level np.float64 never reaches json_default at all.
        return _finite_float_or_marker(value)
    if isinstance(value, np.generic):
        item = value.item()
        return _finite_float_or_marker(item) if isinstance(item, float) else item
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return {
                _strict_json_key(key, _seen, _depth + 1):
                    _strict_json_safe(item, _seen, _depth + 1)
                for key, item in value.items()
            }
        finally:
            _seen.discard(marker)
    if isinstance(value, (list, tuple, set, frozenset)):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return [_strict_json_safe(item, _seen, _depth + 1) for item in value]
        finally:
            _seen.discard(marker)
    if is_dataclass(value) and not isinstance(value, type):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return _strict_json_safe(
                {field.name: getattr(value, field.name) for field in fields(value)},
                _seen, _depth + 1)
        finally:
            _seen.discard(marker)
    if hasattr(value, "as_dict"):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return _strict_json_safe(value.as_dict(), _seen, _depth + 1)
        finally:
            _seen.discard(marker)
    if isinstance(value, np.ndarray):
        marker = id(value)
        if marker in _seen:
            return _REDACTED
        _seen.add(marker)
        try:
            return _strict_json_safe(value.tolist(), _seen, _depth + 1)
        finally:
            _seen.discard(marker)
    if isinstance(value, Path):
        return str(value)
    return value


def json_default(value: Any) -> Any:
    """``json.dumps`` fallback for values sanitize() may have passed through."""
    if hasattr(value, "as_dict"):
        return _strict_json_safe(value.as_dict())
    if is_dataclass(value) and not isinstance(value, type):
        # Walk the dataclass directly (fields -> _strict_json_safe)
        # instead of dataclasses.asdict(): asdict recurses into nested
        # dataclasses itself, so a cyclic dataclass would exhaust the
        # stack before the cycle guard could see it (#212). For
        # acyclic values the result is identical (tuples become lists).
        return _strict_json_safe(value)
    if isinstance(value, np.generic):
        item = value.item()
        return _finite_float_or_marker(item) if isinstance(item, float) else item
    if isinstance(value, np.ndarray):
        return _strict_json_safe(value.tolist())
    if isinstance(value, (set, frozenset)):
        return _strict_json_safe(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")
