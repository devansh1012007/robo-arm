"""Benchmarks must import canonical constants, never re-hardcode them (#176).

PR #175 moved every benchmarks-local copy onto its RoboArm-owned source
(``scenario_names()``, ``intent.PROMPT_VERSION``, ``settings.CATALOG_URL``,
``verification.STRICT_PLACEMENT_TOLERANCE_CM``), but reintroducing a literal
under ``src/backend/benchmarks/`` was caught only by review/grep. This guard is that grep
as an automated, AST-based test over ``src/backend/benchmarks/**/*.py`` (the git-ignored
third-party ``src/backend/benchmarks/upstream/`` checkout is excluded):

- no string literal may contain the prompt-version stem or the catalog host
  (checked after simple constant folding of ``+`` concatenation, bytes
  literals, f-string literal pieces, ``str * int`` repeats, ``%``-format
  and ``str.format``/``format_map`` templates, and ``"".join([...])`` over
  literal lists, including a stem split across pieces separated by
  formatted values);
- no tuple/list/set/dict literal -- including ``+``-concatenated
  containers and dict values -- may enumerate three or more canonical
  scenario names (single-scenario defaults in the converted adapters are
  legitimate and stay allowed; a catalog enumeration must call
  ``scenario_names()``);
- in ``src/backend/benchmarks/converted/`` adapters, no tolerance-named assignment
  (including signature defaults, augmented assignment, tuple-unpacked and
  composed ``float(...)``/``int(...)``/``abs(...)``/``round(...)``/arithmetic
  RHS incl. ``**``), dict entry, or keyword may take a
  numeric literal, and no string may carry
  a hardcoded ``within N cm`` placement prose (the canonical value renders
  through an f-string instead). A bare ``3.0`` ban is deliberately *not*
  used: converted adapters legitimately carry many numeric literals
  (coordinates, seeds, variation), so tolerance semantics are matched by
  name/key/prose shape rather than by value.

Docstrings are exempt (prose mentions are not code constants), as are docs
and ``tests/`` -- this file holds the single ``CATALOG_URL`` pin below.

Accepted residual (#196): deliberate obfuscation that never forms a static
string piece -- ``chr()``/``bytes()`` joins, ``getattr`` tricks, names built
at runtime -- is not folded and remains allowed; this guard targets
accidental copy-back and simple split/concatenation reintroductions, not
adversarial concealment. Comments are likewise invisible to the AST.
Bounded folding (#208/#229/#235): ``str * int`` repeats fold only for a
static non-negative count up to ``_MAX_STATIC_REPEAT`` and only while
the total folded piece count stays within that cap (nested repeats
return a gap instead of compounding), ``**`` folds only for bounded
exponents/results, the split matcher is iterative, and every folding
recursion is depth-capped at ``_MAX_FOLD_DEPTH`` (deep operator
spines return a gap past the cap) -- so a planted absurd form cannot
make the guard allocate unbounded strings/ints, build unbounded
piece lists, or recurse without bound; starred tuple-unpack
assignments remain skipped as documented at ``_numeric_assignments``.

Prose scenario counts in docs/README are deliberately not guarded: a cheap
regex cannot tell a total ("all seven scenarios") from a subset instruction
("pass two scenarios", docs/MODEL_EVALUATION.md), and ``docs/audits/`` are
dated snapshots that must not churn. ``test_evaluation_suite`` pinning
``len(scenario_names()) == 7`` forces the conscious review update when the
catalog grows; that is the accepted disposition for that sub-item.
"""
import ast
import re
import unittest
from pathlib import Path

from roboarm import settings
from roboarm.scenarios import scenario_names

REPOSITORY = Path(__file__).resolve().parents[2]
BENCHMARKS = REPOSITORY / "src" / "backend" / "benchmarks"
FORBIDDEN_SUBSTRINGS = ("bounded-rgbd-next-action", "opencode.ai")
TOLERANCE_NAMES = frozenset({"tolerance_cm", "max_goal_distance_cm"})
_TOLERANCE_PROSE = re.compile(r"\bwithin\s+\d+(?:\.\d+)?\s*cm\b")
_MIN_SCENARIO_ENUMERATION = 3
_MAX_STATIC_REPEAT = 1000
# Deep operator spines (`"x" * 2 * 2 * ...`, long `+` chains) fold
# recursively over AST depth, which the piece cap does not bound
# (#235): past this depth the folders return a gap/`None` (bounded
# skip, same family as the piece cap), and the source walk skips
# fold checks on subtrees deeper than this entirely (per-node
# re-folding those would be quadratic in spine length).
_MAX_FOLD_DEPTH = 100
_PERCENT_SPEC_RE = re.compile(
    r"%(?:\([^)]*\))?[#0\- +]*(?:\*|\d+)?(?:\.(?:\*|\d+))?[diouxXeEfFgGcrsa%]"
)
_BRACE_FIELD_RE = re.compile(r"\{\{|\}\}|\{[^{}]*\}")


def _docstring_constant_ids(tree: ast.AST) -> frozenset[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return frozenset(ids)


def _numeric_constant(node: ast.expr | None, _depth: int = 0) -> int | float | None:
    """Fold a purely numeric literal expression (#195/#208), else ``None``.

    Covers direct constants, ``+x``/``-x``, single-arg ``float(x)``/``int(x)``/
    ``abs(x)`` wraps and ``round(x[, ndigits])``, and arithmetic
    (``+ - * / // % **``) over numeric literals. Anything referencing a name
    (e.g. the canonical tolerance constant) is not a literal and returns
    ``None``, so ``abs(STRICT...)``/``round(STRICT..., 2)`` stay allowed.
    ``**`` is bounded (absurd exponents/results return ``None``) so a planted
    form cannot make the guard build an enormous int. Folding depth is
    capped (#235) so deep operator spines return ``None`` (gap) instead
    of recursing without bound.
    """
    if node is None or _depth > _MAX_FOLD_DEPTH:
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _numeric_constant(node.operand, _depth + 1)
        if operand is None:
            return None
        return -operand if isinstance(node.op, ast.USub) else +operand
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("float", "int", "abs", "round")
        and not node.keywords
        and 1 <= len(node.args) <= 2
    ):
        if node.func.id != "round" and len(node.args) != 1:
            return None
        value = _numeric_constant(node.args[0], _depth + 1)
        if value is None:
            return None
        if node.func.id == "float":
            return float(value)
        if node.func.id == "int":
            return int(value)
        if node.func.id == "abs":
            return abs(value)
        # round(x) / round(x, ndigits) with a folded integer ndigits.
        if len(node.args) == 1:
            return round(value)
        ndigits = _numeric_constant(node.args[1], _depth + 1)
        if ndigits is None or not isinstance(ndigits, int) or isinstance(ndigits, bool):
            return None
        try:
            return round(value, ndigits)
        except (TypeError, ValueError, OverflowError):
            return None
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
    ):
        left = _numeric_constant(node.left, _depth + 1)
        right = _numeric_constant(node.right, _depth + 1)
        if left is None or right is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Pow):
                if isinstance(right, int) and abs(right) > 1024 and abs(left) > 1:
                    return None
                if (
                    isinstance(left, int) and isinstance(right, int) and right > 0
                    and right * max(1, abs(left).bit_length()) > 16384
                ):
                    return None
                return left**right
            return left % right
        except (ZeroDivisionError, OverflowError):
            return None
    return None


def _is_tolerance_assignment(name: str) -> bool:
    # Exact API field/default names, plus renamed module constants such as
    # ``GOAL_TOLERANCE_CM = 3.0`` (dict keys/keywords stay exact: they are API
    # field names, not local bindings).
    return name in TOLERANCE_NAMES or name.lower().endswith("tolerance_cm")


def _assigned_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Attribute):
        return [target.attr]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for element in target.elts:
            names.extend(_assigned_names(element))
        return names
    return []


def _numeric_assignments(target: ast.expr, value: ast.expr | None) -> list[tuple[str, int | float]]:
    """Pair tolerance-checkable ``(name, numeric_value)`` from an assignment.

    Handles plain targets and tuple/list unpacking (``tolerance_cm, x = 2.5, 1``,
    recursively), with each RHS element folded by :func:`_numeric_constant`.
    A starred or length-mismatched unpack yields nothing for that pair.
    """
    if value is None:
        return []
    if isinstance(target, (ast.Tuple, ast.List)):
        if not isinstance(value, (ast.Tuple, ast.List)) or len(target.elts) != len(value.elts):
            return []
        if any(isinstance(element, ast.Starred) for element in target.elts):
            return []
        pairs: list[tuple[str, int | float]] = []
        for sub_target, sub_value in zip(target.elts, value.elts):
            pairs.extend(_numeric_assignments(sub_target, sub_value))
        return pairs
    numeric = _numeric_constant(value)
    if numeric is None:
        return []
    return [(name, numeric) for name in _assigned_names(target)]


def _argument_default_pairs(arguments: ast.arguments) -> list[tuple[ast.arg, ast.expr]]:
    """Pair parameters with their defaults (positional tail + kwonly)."""
    positional = list(arguments.posonlyargs) + list(arguments.args)
    pairs: list[tuple[ast.arg, ast.expr]] = []
    if arguments.defaults:
        pairs.extend(zip(positional[-len(arguments.defaults):], arguments.defaults))
    for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        if default is not None:
            pairs.append((arg, default))
    return pairs


def _decode_bytes(value: bytes) -> str:
    return value.decode("utf-8", "ignore")


def _static_formatted_value(node: ast.FormattedValue, _depth: int = 0) -> str | None:
    """Fold one f-string formatted value if it is statically known."""
    raw: object
    if isinstance(node.value, ast.Constant) and isinstance(
        node.value.value, (str, bytes, int, float)
    ) and not isinstance(node.value.value, bool):
        raw = _decode_bytes(node.value.value) if isinstance(node.value.value, bytes) else node.value.value
    else:
        folded = _static_str(node.value, _depth + 1)
        if folded is None:
            return None
        raw = folded
    if node.conversion == 114:  # !r
        raw = repr(raw)
    elif node.conversion == 97:  # !a
        raw = ascii(raw)
    elif node.conversion == 115:  # !s (also -1, the default)
        raw = str(raw)
    elif node.conversion != -1:
        return None
    spec = "" if node.format_spec is None else _static_str(node.format_spec, _depth + 1)
    if spec is None:
        return None
    try:
        return format(raw, spec)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _split_template_pieces(
    pieces: list[str | None], pattern: re.Pattern, double_map: dict[str, str],
) -> list[str | None]:
    """Split literal pieces at format specs, each spec becoming a gap.

    ``%%``/``{{``/``}}`` escapes become their single literal character;
    every other ``%``/``{}`` spec is a ``None`` gap, exactly like an
    f-string formatted value.
    """
    split: list[str | None] = []
    for piece in pieces:
        if piece is None:
            split.append(None)
            continue
        position = 0
        for match in pattern.finditer(piece):
            if match.start() > position:
                split.append(piece[position:match.start()])
            split.append(double_map.get(match.group(0), None))
            position = match.end()
        if position < len(piece) or position == 0:
            split.append(piece[position:])
    return split


def _str_pieces(node: ast.expr, _depth: int = 0) -> list[str | None] | None:
    """Literal pieces of a str/bytes expression, ``None`` marking a gap.

    Covers constants (str and bytes), f-strings (a statically known
    formatted value is a literal piece, anything else is a gap), ``+``
    concatenation of such expressions (a non-static operand of a
    concatenation that otherwise involves a string form is likewise a
    gap), ``str * int`` repeats of a static count (#208), ``%``-format
    and ``str.format``/``format_map`` templates (specs are gaps), and
    ``sep.join([...])`` over a literal list/tuple/set with a static
    separator. Returns ``None`` for expressions with no string-form
    operand. Folding depth is capped (#235): past ``_MAX_FOLD_DEPTH``
    the fold returns ``None`` (gap) instead of recursing down deep
    operator spines without bound.
    """
    if _depth > _MAX_FOLD_DEPTH:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        return [_decode_bytes(node.value)]
    if isinstance(node, ast.JoinedStr):
        pieces: list[str | None] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                pieces.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                pieces.append(_static_formatted_value(value, _depth + 1))
            else:  # pragma: no cover - JoinedStr only holds the above
                pieces.append(None)
        return pieces
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _str_pieces(node.left, _depth + 1)
        right = _str_pieces(node.right, _depth + 1)
        if left is None and right is None:
            return None
        # A non-static operand between literal pieces is a gap, exactly
        # like a formatted value in an f-string (``"a-" + x + "b"``).
        return (left if left is not None else [None]) + (right if right is not None else [None])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        # ``"bounded-rgbd-" * 1`` / ``1 * "bounded-rgbd-"`` (#208): a
        # string form repeated by a folded integer count. Counts beyond
        # _MAX_STATIC_REPEAT are not folded (accepted bound, see module
        # docstring); a negative count is the empty string at runtime.
        # The cap bounds total folded pieces, not just each count
        # (#229): nested repeats (`("x" * 100) * 100`) stop compounding
        # once `len(pieces) * count` would exceed _MAX_STATIC_REPEAT.
        for pieces_node, count_node in ((node.left, node.right), (node.right, node.left)):
            pieces = _str_pieces(pieces_node, _depth + 1)
            if pieces is None:
                continue
            count = _numeric_constant(count_node, _depth + 1)
            if isinstance(count, int) and not isinstance(count, bool):
                if count < 0:
                    return []
                if count <= _MAX_STATIC_REPEAT \
                        and len(pieces) * count <= _MAX_STATIC_REPEAT:
                    return pieces * count
            return None
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        # ``"bounded-rgbd-%s-next-action" % x`` (#208): the template's
        # literal pieces with each % spec as a gap.
        template = _str_pieces(node.left, _depth + 1)
        if template is None:
            return None
        return _split_template_pieces(template, _PERCENT_SPEC_RE, {"%%": "%"})
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "join" and len(node.args) == 1 and not node.keywords:
            separator_pieces = _str_pieces(node.func.value, _depth + 1)
            container = node.args[0]
            if (
                separator_pieces is not None
                and all(piece is not None for piece in separator_pieces)
                and isinstance(container, (ast.List, ast.Tuple, ast.Set))
            ):
                separator = "".join(piece for piece in separator_pieces if piece is not None)
                pieces = []
                for index, element in enumerate(container.elts):
                    if index and separator:
                        pieces.append(separator)
                    element_pieces = _str_pieces(element, _depth + 1)
                    pieces.extend(element_pieces if element_pieces is not None else [None])
                return pieces
            return None
        if node.func.attr in ("format", "format_map"):
            template = _str_pieces(node.func.value, _depth + 1)
            if template is None:
                return None
            return _split_template_pieces(
                template, _BRACE_FIELD_RE, {"{{": "{", "}}": "}"})
    return None


def _static_str(node: ast.expr | None, _depth: int = 0) -> str | None:
    """Fold a fully static str/bytes expression (#196), else ``None``."""
    if node is None:
        return None
    pieces = _str_pieces(node, _depth)
    if pieces is None or any(piece is None for piece in pieces):
        return None
    return "".join(piece for piece in pieces if piece is not None)


def _static_prefix(pieces: list[str | None]) -> str:
    prefix: list[str] = []
    for piece in pieces:
        if piece is None:
            break
        prefix.append(piece)
    return "".join(prefix)


def _forbidden_split_across_pieces(pieces: list[str | None], forbidden: str) -> bool:
    """Whether ``forbidden`` segments across literal pieces in order (#196).

    A formatted-value gap may supply nothing between pieces, so the stem
    is caught when successive literal pieces each supply a ``>=3``-char
    segment (a short final segment may complete it). Requiring segments
    of at least three characters keeps ordinary f-strings -- whose
    fragments can share single letters -- from false-positiving.

    Evaluated as an iterative suffix DP over (piece index, forbidden
    offset) instead of recursing per piece (#229): a repeat-folded
    piece list can hold up to ``_MAX_STATIC_REPEAT`` literals, whose
    recursion depth would exceed the interpreter stack.
    """
    literals = [piece for piece in pieces if piece]
    if len(literals) < 2:
        return False
    width = len(forbidden)
    # dp_next[pos]: literals[index+1:] can supply forbidden[pos:].
    # Base row (past the last literal): only the empty remainder.
    dp_next = [pos == width for pos in range(width + 1)]
    for index in range(len(literals) - 1, -1, -1):
        piece = literals[index]
        dp_cur = [False] * (width + 1)
        dp_cur[width] = True
        for pos in range(width):
            if dp_next[pos]:  # skip this piece entirely
                dp_cur[pos] = True
                continue
            remaining = width - pos
            lengths = [remaining] if remaining < 3 else range(3, remaining + 1)
            dp_cur[pos] = any(
                forbidden[pos:pos + length] in piece
                and dp_next[pos + length]
                for length in lengths
            )
        dp_next = dp_cur
    return dp_next[0]


def _scenario_names_in(
    node: ast.expr, scenario_set: frozenset[str], _depth: int = 0,
    _memo: dict[int, set[str]] | None = None,
) -> set[str]:
    """Canonical scenario names named anywhere inside ``node`` (#196).

    Flattens nested tuple/list/set literals, ``+``-concatenated
    containers, dict keys *and* values, starred elements, and statically
    folded str/bytes pieces (so ``"dense_" + "cluster"`` counts).
    Descent is depth-capped (#235): past ``_MAX_FOLD_DEPTH`` the
    subtree contributes no names (bounded skip) instead of recursing
    down deep operator spines without bound.
    """
    if _depth > _MAX_FOLD_DEPTH:
        return set()
    if _memo is not None and id(node) in _memo:
        return _memo[id(node)]
    names: set[str] = set()
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if node.value in scenario_set:
            names.add(node.value)
    elif isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        decoded = _decode_bytes(node.value)
        if decoded in scenario_set:
            names.add(decoded)
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        for element in node.elts:
            names.update(_scenario_names_in(element, scenario_set, _depth + 1, _memo))
    elif isinstance(node, ast.Dict):
        for key in node.keys:
            if key is not None:
                names.update(_scenario_names_in(key, scenario_set, _depth + 1, _memo))
        for value in node.values:
            names.update(_scenario_names_in(value, scenario_set, _depth + 1, _memo))
    elif isinstance(node, ast.Starred):
        names.update(_scenario_names_in(node.value, scenario_set, _depth + 1, _memo))
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult, ast.Mod)):
        folded = _static_str(node)
        if folded is not None and folded in scenario_set:
            names.add(folded)
        names.update(_scenario_names_in(node.left, scenario_set, _depth + 1, _memo))
        names.update(_scenario_names_in(node.right, scenario_set, _depth + 1, _memo))
    elif isinstance(node, ast.Call):
        folded = _static_str(node)
        if folded is not None and folded in scenario_set:
            names.add(folded)
    elif isinstance(node, ast.JoinedStr):
        folded = _static_str(node)
        if folded is not None and folded in scenario_set:
            names.add(folded)
    if _memo is not None:
        _memo[id(node)] = names
    return names


def violations_for_source(source: str, *, converted: bool) -> list[str]:
    """Return literal-reintroduction violations in one benchmarks source text."""
    tree = ast.parse(source)
    docstring_ids = _docstring_constant_ids(tree)
    scenario_set = frozenset(scenario_names())
    violations: list[str] = []
    # Subtree heights (children before parents in reversed BFS order),
    # for the #235 bounded skip below.
    heights: dict[int, int] = {}
    for _node in reversed(list(ast.walk(tree))):
        heights[id(_node)] = 1 + max(
            (heights[id(child)] for child in ast.iter_child_nodes(_node)),
            default=0,
        )
    scenario_memo: dict[int, set[str]] = {}

    def check_string_pieces(node: ast.expr, pieces: list[str | None]) -> None:
        # #196: folded full-static string, static prefix up to the first
        # gap, and (for forbidden stems only) a split across literal
        # pieces separated by formatted-value gaps. Tolerance prose is
        # checked on folded/prefix text only, so the legitimate
        # f"within {STRICT_PLACEMENT_TOLERANCE_CM:g} cm" rendering --
        # whose numeric part comes from the canonical constant -- is
        # not flagged.
        candidates: list[str] = []
        if all(piece is not None for piece in pieces):
            candidates.append("".join(piece for piece in pieces if piece is not None))
        prefix = _static_prefix(pieces)
        if prefix and prefix not in candidates:
            candidates.append(prefix)
        for text in candidates:
            for forbidden in FORBIDDEN_SUBSTRINGS:
                if forbidden in text:
                    violations.append(f"line {node.lineno}: hardcoded {forbidden!r} literal")
            if converted and _TOLERANCE_PROSE.search(text):
                violations.append(f"line {node.lineno}: hardcoded tolerance prose {text!r}")
        for forbidden in FORBIDDEN_SUBSTRINGS:
            if any(forbidden in text for text in candidates):
                continue
            if _forbidden_split_across_pieces(pieces, forbidden):
                violations.append(
                    f"line {node.lineno}: hardcoded {forbidden!r} literal "
                    "split across string pieces"
                )

    for node in ast.walk(tree):
        # Deep operator spines: fold checks on subtrees deeper than
        # _MAX_FOLD_DEPTH are skipped (bounded skip, #235) -- the
        # folders themselves return gaps past the cap, and re-folding
        # every spine node from the walk would be quadratic.
        deep = heights[id(node)] > _MAX_FOLD_DEPTH
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (str, bytes))
            and id(node) not in docstring_ids
        ):
            text = node.value if isinstance(node.value, str) else _decode_bytes(node.value)
            for forbidden in FORBIDDEN_SUBSTRINGS:
                if forbidden in text:
                    violations.append(f"line {node.lineno}: hardcoded {forbidden!r} literal")
            if converted and _TOLERANCE_PROSE.search(text):
                violations.append(f"line {node.lineno}: hardcoded tolerance prose {text!r}")
        if isinstance(node, ast.JoinedStr):
            pieces = None if deep else _str_pieces(node)
            if pieces is not None:
                check_string_pieces(node, pieces)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult, ast.Mod)):
            pieces = None if deep else _str_pieces(node)
            if pieces is not None:
                check_string_pieces(node, pieces)
        if isinstance(node, ast.Call):
            pieces = None if deep else _str_pieces(node)
            if pieces is not None:
                check_string_pieces(node, pieces)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            names = set() if deep else _scenario_names_in(
                node, scenario_set, _memo=scenario_memo)
            if len(names) >= _MIN_SCENARIO_ENUMERATION:
                violations.append(
                    f"line {node.lineno}: hardcoded scenario enumeration {sorted(names)}; "
                    "use scenario_names()"
                )
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            names = set() if deep else _scenario_names_in(
                node, scenario_set, _memo=scenario_memo)
            if len(names) >= _MIN_SCENARIO_ENUMERATION:
                violations.append(
                    f"line {node.lineno}: hardcoded scenario enumeration {sorted(names)}; "
                    "use scenario_names()"
                )
        if isinstance(node, ast.Dict):
            names = set() if deep else _scenario_names_in(
                node, scenario_set, _memo=scenario_memo)
            if len(names) >= _MIN_SCENARIO_ENUMERATION:
                violations.append(
                    f"line {node.lineno}: hardcoded scenario enumeration {sorted(names)}; "
                    "use scenario_names()"
                )
            if converted:
                for key, value in zip(node.keys, node.values):
                    if (
                        isinstance(key, ast.Constant)
                        and isinstance(key.value, str)
                        and key.value in TOLERANCE_NAMES
                        and _numeric_constant(value) is not None
                    ):
                        violations.append(
                            f"line {key.lineno}: {key.value} given numeric literal "
                            f"{_numeric_constant(value)!r}; use STRICT_PLACEMENT_TOLERANCE_CM"
                        )
        if converted and isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name, numeric in _numeric_assignments(target, node.value):
                    if _is_tolerance_assignment(name):
                        violations.append(
                            f"line {node.lineno}: {name} assigned numeric literal "
                            f"{numeric!r}; use STRICT_PLACEMENT_TOLERANCE_CM"
                        )
        if converted and isinstance(node, ast.AugAssign):
            for name in _assigned_names(node.target):
                numeric = _numeric_constant(node.value)
                if _is_tolerance_assignment(name) and numeric is not None:
                    violations.append(
                        f"line {node.lineno}: {name} assigned numeric literal "
                        f"{numeric!r}; use STRICT_PLACEMENT_TOLERANCE_CM"
                    )
        if converted and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for arg, default in _argument_default_pairs(node.args):
                numeric = _numeric_constant(default)
                if _is_tolerance_assignment(arg.arg) and numeric is not None:
                    violations.append(
                        f"line {default.lineno}: {arg.arg} given numeric literal "
                        f"{numeric!r}; use STRICT_PLACEMENT_TOLERANCE_CM"
                    )
        if converted and isinstance(node, ast.keyword):
            if node.arg in TOLERANCE_NAMES and _numeric_constant(node.value) is not None:
                violations.append(
                    f"line {node.lineno}: {node.arg} given numeric literal "
                    f"{_numeric_constant(node.value)!r}; use STRICT_PLACEMENT_TOLERANCE_CM"
                )
    # Nested forms can be reported by both an outer and an inner walk
    # node with the identical message; collapse exact duplicates.
    return list(dict.fromkeys(violations))


def benchmark_python_files() -> list[Path]:
    return sorted(
        path
        for path in BENCHMARKS.rglob("*.py")
        if "upstream" not in path.relative_to(BENCHMARKS).parts and "__pycache__" not in path.parts
    )


class BenchmarksConstantsTests(unittest.TestCase):
    def test_benchmarks_do_not_rehardcode_canonical_constants(self):
        files = benchmark_python_files()
        relative = {path.relative_to(REPOSITORY).as_posix() for path in files}
        # Non-vacuous: the guard must actually scan the migrated modules.
        for expected in (
            "src/backend/benchmarks/live_evaluation.py",
            "src/backend/benchmarks/model_catalog.py",
            "src/backend/benchmarks/converted/libero_agentic.py",
            "src/backend/benchmarks/converted/calvin_agentic.py",
            "src/backend/benchmarks/converted/simpler_agentic.py",
        ):
            self.assertIn(expected, relative)
        violations = []
        for path in files:
            converted = path.relative_to(BENCHMARKS).parts[0] == "converted"
            for violation in violations_for_source(path.read_text(encoding="utf-8"), converted=converted):
                violations.append(f"{path.relative_to(REPOSITORY)}: {violation}")
        self.assertEqual(violations, [])

    def test_guard_catches_reintroduced_literals(self):
        cases = {
            "prompt-version literal": ('PROMPT_VERSION = "bounded-rgbd-next-action-v9"\n', False),
            "catalog-url literal": ('URL = "https://opencode.ai/inference/go/v1/models"\n', False),
            "scenario enumeration": (f"CHOICES = {scenario_names()!r}\n", False),
            "tolerance annotation default": ("tolerance_cm: float = 2.5\n", True),
            "renamed tolerance constant": ("GOAL_TOLERANCE_CM = 3.0\n", True),
            "tolerance dict literal": ('RESULT = {"max_goal_distance_cm": 3.0}\n', True),
            "tolerance keyword literal": ("check(tolerance_cm=2.5)\n", True),
            "tolerance prose": ('RULE = "released within 3 cm of the goal"\n', True),
            # #195: signature defaults, AugAssign, composed/tuple RHS.
            "tolerance function default": ("def f(tolerance_cm=2.5): pass\n", True),
            "tolerance annotated default": ("def f(tolerance_cm: float = 2.5): pass\n", True),
            "tolerance async default": ("async def f(tolerance_cm=2.5): pass\n", True),
            "tolerance lambda default": ("f = lambda tolerance_cm=2.5: tolerance_cm\n", True),
            "tolerance kwonly default": ("def f(*, tolerance_cm=2.5): pass\n", True),
            "max-goal function default": ("def f(max_goal_distance_cm=3.0): pass\n", True),
            "tolerance positional-or-keyword default": ("def f(seed=0, tolerance_cm=2.5): pass\n", True),
            "renamed tolerance function default": ("def f(goal_tolerance_cm=2.5): pass\n", True),
            "tolerance augmented assignment": ("tolerance_cm += 1.0\n", True),
            "renamed tolerance augmented assignment": ("x_tolerance_cm += 1.0\n", True),
            "tolerance float-wrapped RHS": ("tolerance_cm = float(3.0)\n", True),
            "tolerance annotated float RHS": ("tolerance_cm: float = float(3.0)\n", True),
            "tolerance arithmetic RHS": ("tolerance_cm = 2.0 + 1.0\n", True),
            "tolerance unary-plus RHS": ("tolerance_cm = +3.0\n", True),
            "tolerance tuple-unpack RHS": ("tolerance_cm, x = 2.5, 1\n", True),
            "tolerance nested tuple-unpack RHS": ("(tolerance_cm, x), y = (2.5, 1), 2\n", True),
            "tolerance dict composed literal": ('RESULT = {"tolerance_cm": 2.0 + 1.0}\n', True),
            "tolerance keyword composed literal": ("check(tolerance_cm=float(3.0))\n", True),
            # #208: abs/round wraps and Pow arithmetic folding.
            "tolerance abs-wrapped RHS": ("tolerance_cm = abs(3.0)\n", True),
            "tolerance abs-wrapped default": ("def f(tolerance_cm=abs(-3.0)): pass\n", True),
            "tolerance abs-wrapped keyword": ("check(tolerance_cm=abs(3.0))\n", True),
            "tolerance round-wrapped RHS": ("tolerance_cm = round(3.0)\n", True),
            "tolerance round-ndigits RHS": ("tolerance_cm = round(2.55, 1)\n", True),
            "tolerance pow RHS": ("tolerance_cm = 2**1\n", True),
            "tolerance pow float RHS": ("tolerance_cm = 3.0**1\n", True),
            "tolerance nested abs-round RHS": ("tolerance_cm = abs(round(-3.0))\n", True),
        }
        names = scenario_names()
        cases.update({
            # #196: split/concat/bytes forms of the forbidden strings,
            # concatenated scenario containers, and dict-value scenarios.
            "prompt-version binop concat": ('P = "bounded-rgbd-" + "next-action-v99"\n', False),
            "prompt-version binop variable split": ('P = "bounded-rgbd-" + x + "next-action"\n', False),
            "catalog-host binop concat": ('URL = "https://open" + "code.ai/x"\n', False),
            "prompt-version f-string split": ('P = f"bounded-rgbd-{x}-next-action"\n', False),
            "prompt-version f-string prefix": ('P = f"bounded-rgbd-next-action-{x}"\n', False),
            "prompt-version f-string static": ("P = f\"{'bounded-rgbd-next-action-v99'}\"\n", False),
            "prompt-version bytes literal": ('P = b"bounded-rgbd-next-action"\n', False),
            "prompt-version bytes concat": ('P = b"bounded-rgbd-" + b"next-action"\n', False),
            "scenario tuple concat 2+2": (
                f"CHOICES = ({names[0]!r}, {names[1]!r}) + ({names[2]!r}, {names[3]!r})\n", False),
            "scenario list concat 2+2": (
                f"CHOICES = [{names[0]!r}, {names[1]!r}] + [{names[2]!r}, {names[3]!r}]\n", False),
            "scenario dict values": (
                f'CHOICES = {{"a": {names[0]!r}, "b": {names[1]!r}, "c": {names[2]!r}}}\n', False),
            "forbidden dict-value concat": ('RESULT = {"k": "bounded-rgbd-" + "next-action"}\n', False),
            "forbidden dict-value bytes": ('RESULT = {"k": b"bounded-rgbd-next-action"}\n', False),
            "split scenario name in tuple": (
                f"CHOICES = ({names[0][:5]!r} + {names[0][5:]!r}, {names[1]!r}, {names[2]!r})\n", False),
            "tolerance prose binop concat": ('RULE = "within " + "3 cm"\n', True),
            # #208: str-repeat, %-format, join, and str.format splits.
            "prompt-version str-repeat split": (
                'P = ("bounded-rgbd-" * 1) + "next-action"\n', False),
            "prompt-version str-repeat reversed split": (
                'P = (1 * "bounded-rgbd-") + "next-action"\n', False),
            "prompt-version bytes repeat split": (
                'P = (b"bounded-rgbd-" * 1) + b"next-action"\n', False),
            "prompt-version percent-format split": (
                'P = "bounded-rgbd-%s-next-action" % x\n', False),
            "prompt-version percent-format tuple split": (
                'P = "bounded-rgbd-%s%s-next-action" % (x, y)\n', False),
            "prompt-version join split": (
                'P = "".join(["bounded-rgbd-", "next-action"])\n', False),
            "prompt-version join separator split": (
                'P = "-".join(["bounded-rgbd", "next", "action"])\n', False),
            "prompt-version format split": (
                'P = "bounded-rgbd-{}-next-action".format(x)\n', False),
            "prompt-version format-map split": (
                'P = "bounded-rgbd-{part}-next-action".format_map(m)\n', False),
        })
        for label, (source, converted) in cases.items():
            with self.subTest(label=label):
                self.assertNotEqual(violations_for_source(source, converted=converted), [])

    def test_guard_allows_legitimate_uses(self):
        names = scenario_names()
        cases = {
            "docstring prose": (
                '"""Prose may mention bounded-rgbd-next-action and opencode.ai."""\nVALUE = 1\n',
                False,
            ),
            "single scenario default": (f"scenario: str = {names[0]!r}\n", False),
            "two-scenario subset": (f"PAIR = ({names[0]!r}, {names[1]!r})\n", False),
            "tolerance via canonical constant": (
                "tolerance_cm: float = STRICT_PLACEMENT_TOLERANCE_CM\n",
                True,
            ),
            "tolerance prose via f-string": (
                'RULE = f"released within {STRICT_PLACEMENT_TOLERANCE_CM:g} cm"\n',
                True,
            ),
            # #195 negative controls: non-tolerance names/defaults and
            # canonical-derived values stay untouched.
            "non-tolerance function defaults": ("def f(variation_cm=2.0, seed=1): pass\n", True),
            "non-tolerance lambda default": ("f = lambda variation_cm=2.0: variation_cm\n", True),
            "non-tolerance annotated default": ("def f(variation_cm: float = 2.0): pass\n", True),
            "tolerance canonical function default": (
                "def f(tolerance_cm=STRICT_PLACEMENT_TOLERANCE_CM): pass\n", True),
            "tolerance canonical float default": (
                "def f(tolerance_cm=float(STRICT_PLACEMENT_TOLERANCE_CM)): pass\n", True),
            "tolerance canonical lambda default": (
                "f = lambda tolerance_cm=STRICT_PLACEMENT_TOLERANCE_CM: tolerance_cm\n", True),
            "non-tolerance augmented assignment": ("other += 1.0\nvariation_cm += 1.0\n", True),
            "non-tolerance composed RHS": ("speed_cm = 2.0 + 1.0\n", True),
            "non-tolerance tuple unpack": ("a, b = 2.5, 1\n", True),
            "tolerance canonical tuple unpack": (
                "tolerance_cm, x = STRICT_PLACEMENT_TOLERANCE_CM, 1\n", True),
            "tolerance canonical-derived RHS": (
                "tolerance_cm = STRICT_PLACEMENT_TOLERANCE_CM + offset\n", True),
            # #208 negative controls: abs/round/Pow stay allowed off
            # tolerance names and on canonical/variable operands.
            "non-tolerance abs RHS": ("speed_cm = abs(-2.0)\nx = abs(3.0)\n", True),
            "non-tolerance round RHS": ("variation_cm = round(2.0)\n", True),
            "tolerance abs canonical RHS": (
                "tolerance_cm = abs(STRICT_PLACEMENT_TOLERANCE_CM)\n", True),
            "tolerance abs variable RHS": ("tolerance_cm = abs(offset)\n", True),
            "tolerance round canonical RHS": (
                "tolerance_cm = round(STRICT_PLACEMENT_TOLERANCE_CM, 2)\n", True),
            "non-tolerance pow RHS": ("width = 2**3\nspeed = 2.0**2\n", True),
            "tolerance pow variable exponent": ("tolerance_cm = 2**exponent\n", True),
            "tolerance pow canonical base": (
                "tolerance_cm = STRICT_PLACEMENT_TOLERANCE_CM ** 1\n", True),
            # Starred unpack stays skipped (documented accepted bound).
            "tolerance starred unpack (accepted residual)": (
                "tolerance_cm, *rest = 2.5, 1, 2\n", True),
        }
        cases.update({
            # #196 negative controls: partial stems, runtime-built
            # strings (accepted residual), and sub-threshold totals.
            "partial stem binop concat": ('P = "bounded-" + "something-else"\n', False),
            "variable binop concat": ('P = "prefix-" + suffix + "-suffix"\n', False),
            "ordinary f-string": ('P = f"version-{x}-next"\n', False),
            "harmless bytes literal": ('P = b"hello"\n', False),
            "runtime chr join (accepted residual)": (
                'P = "".join(chr(c) for c in [98, 111])\n', False),
            "scenario concat below threshold": (
                f"PAIR = ({names[0]!r},) + ({names[1]!r},)\n", False),
            "two scenario dict values": (
                f'PAIR = {{"a": {names[0]!r}, "b": {names[1]!r}}}\n', False),
            "non-scenario dict values": ('RESULT = {"a": "alpha", "b": "beta", "c": "gamma"}\n', False),
            # #208 negative controls: partial stems and ordinary
            # repeat/format/join uses never form a forbidden stem.
            "partial stem str-repeat split": (
                'P = ("bounded-" * 1) + "something-else"\n', False),
            "harmless str repeats": ('P = "ab" * 3\nQ = ("x-" * 2) + "y"\n', False),
            "percent-format harmless": ('P = "hello %s world" % name\n', False),
            "percent-format partial stem": ('P = "bounded-%s" % x\n', False),
            "join harmless": ('P = "".join(["alpha", "beta"])\n', False),
            "join partial stem": ('P = "".join(["bounded-", "something"])\n', False),
            "format harmless": ('P = "hello {} world".format(name)\n', False),
            "format partial stem": ('P = "bounded-{}-other".format(x)\n', False),
        })
        for label, (source, converted) in cases.items():
            with self.subTest(label=label):
                self.assertEqual(violations_for_source(source, converted=converted), [])

    def test_guard_repeat_folding_is_bounded(self):
        # Issue #229: the per-node repeat cap did not bound total
        # folded pieces, and the split matcher recursed per literal,
        # so max/nested repeats (`"x" * 1000`, `(("bounded-rgbd-" *
        # 100) * 100)`) crashed the guard with RecursionError. Total
        # pieces are capped in _str_pieces and the matcher is
        # iterative now; these forms must return promptly (a verdict,
        # never a raise), while the *1 split positive control is
        # still caught.
        import time

        cases = [
            ('P = ("bounded-rgbd-" * 1000)\n', False, []),
            ('P = (("bounded-rgbd-" * 100) * 100)\n', False, []),
            ('P = "x" * 1000\n', False, []),
            ('P = "ab" * 600\n', False, []),
            # Issue #235: deep left-nested operator spines crashed
            # by AST-depth recursion in the folders (`"x" * 2 * 2
            # ...` x5000 new via the Mult recursion, long `+` chains
            # pre-existing). Folding is depth-capped (gap past
            # _MAX_FOLD_DEPTH) and the walk skips fold checks on
            # deeper subtrees (bounded skip), so these return
            # promptly with a verdict instead of RecursionError.
            ('P = "x"' + '*2' * 500 + '\n', False, []),
            ('P = "x"' + '*2' * 5000 + '\n', False, []),
            ('P = ' + '+'.join(['"x"'] * 1000) + '\n', False, []),
            ('P = ' + '+'.join(['"x"'] * 5000) + '\n', False, []),
            ('P = ("bounded-rgbd-" * 1) + "next-action"\n', False, "caught"),
        ]
        for source, converted, expected in cases:
            with self.subTest(source=source.strip()):
                start = time.perf_counter()
                violations = violations_for_source(source, converted=converted)
                self.assertLess(time.perf_counter() - start, 2.0)
                if expected == "caught":
                    self.assertNotEqual(violations, [])
                else:
                    self.assertEqual(violations, expected)

    def test_catalog_url_is_pinned(self):
        # The single allowed CATALOG_URL literal pin: a typo in settings.py
        # must fail here even though the discovery tests mock urlopen.
        self.assertEqual(settings.CATALOG_URL, "https://opencode.ai/inference/go/v1/models")
        from benchmarks.model_catalog import CATALOG_URL as catalog_url

        self.assertEqual(catalog_url, settings.CATALOG_URL)


if __name__ == "__main__":
    unittest.main()
