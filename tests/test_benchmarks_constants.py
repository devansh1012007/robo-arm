"""Benchmarks must import canonical constants, never re-hardcode them (#176).

PR #175 moved every benchmarks-local copy onto its RoboArm-owned source
(``scenario_names()``, ``intent.PROMPT_VERSION``, ``settings.CATALOG_URL``,
``verification.STRICT_PLACEMENT_TOLERANCE_CM``), but reintroducing a literal
under ``benchmarks/`` was caught only by review/grep. This guard is that grep
as an automated, AST-based test over ``benchmarks/**/*.py`` (the git-ignored
third-party ``benchmarks/upstream/`` checkout is excluded):

- no string literal may contain the prompt-version stem or the catalog host
  (checked after simple constant folding of ``+`` concatenation, bytes
  literals, and f-string literal pieces, including a stem split across
  f-string pieces separated by formatted values);
- no tuple/list/set/dict literal -- including ``+``-concatenated
  containers and dict values -- may enumerate three or more canonical
  scenario names (single-scenario defaults in the converted adapters are
  legitimate and stay allowed; a catalog enumeration must call
  ``scenario_names()``);
- in ``benchmarks/converted/`` adapters, no tolerance-named assignment
  (including signature defaults, augmented assignment, tuple-unpacked and
  composed ``float(...)``/arithmetic RHS), dict entry, or keyword may take a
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

REPOSITORY = Path(__file__).resolve().parents[1]
BENCHMARKS = REPOSITORY / "benchmarks"
FORBIDDEN_SUBSTRINGS = ("bounded-rgbd-next-action", "opencode.ai")
TOLERANCE_NAMES = frozenset({"tolerance_cm", "max_goal_distance_cm"})
_TOLERANCE_PROSE = re.compile(r"\bwithin\s+\d+(?:\.\d+)?\s*cm\b")
_MIN_SCENARIO_ENUMERATION = 3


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


def _numeric_constant(node: ast.expr | None) -> int | float | None:
    """Fold a purely numeric literal expression (#195), else ``None``.

    Covers direct constants, ``+x``/``-x``, single-arg ``float(x)``/``int(x)``
    wraps, and arithmetic (``+ - * / // %``) over numeric literals. Anything
    referencing a name (e.g. the canonical tolerance constant) is not a
    literal and returns ``None``.
    """
    if node is None:
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _numeric_constant(node.operand)
        if operand is None:
            return None
        return -operand if isinstance(node.op, ast.USub) else +operand
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("float", "int")
        and len(node.args) == 1
        and not node.keywords
    ):
        value = _numeric_constant(node.args[0])
        return None if value is None else (float(value) if node.func.id == "float" else int(value))
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)
    ):
        left = _numeric_constant(node.left)
        right = _numeric_constant(node.right)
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
            return left % right
        except ZeroDivisionError:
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


def _static_formatted_value(node: ast.FormattedValue) -> str | None:
    """Fold one f-string formatted value if it is statically known."""
    raw: object
    if isinstance(node.value, ast.Constant) and isinstance(
        node.value.value, (str, bytes, int, float)
    ) and not isinstance(node.value.value, bool):
        raw = _decode_bytes(node.value.value) if isinstance(node.value.value, bytes) else node.value.value
    else:
        folded = _static_str(node.value)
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
    spec = "" if node.format_spec is None else _static_str(node.format_spec)
    if spec is None:
        return None
    try:
        return format(raw, spec)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _str_pieces(node: ast.expr) -> list[str | None] | None:
    """Literal pieces of a str/bytes expression, ``None`` marking a gap.

    Covers constants (str and bytes), f-strings (a statically known
    formatted value is a literal piece, anything else is a gap), and
    ``+`` concatenation of such expressions (a non-static operand of a
    concatenation that otherwise involves a string form is likewise a
    gap). Returns ``None`` for expressions with no string-form operand.
    """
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
                pieces.append(_static_formatted_value(value))
            else:  # pragma: no cover - JoinedStr only holds the above
                pieces.append(None)
        return pieces
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _str_pieces(node.left)
        right = _str_pieces(node.right)
        if left is None and right is None:
            return None
        # A non-static operand between literal pieces is a gap, exactly
        # like a formatted value in an f-string (``"a-" + x + "b"``).
        return (left if left is not None else [None]) + (right if right is not None else [None])
    return None


def _static_str(node: ast.expr | None) -> str | None:
    """Fold a fully static str/bytes expression (#196), else ``None``."""
    if node is None:
        return None
    pieces = _str_pieces(node)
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
    """
    literals = [piece for piece in pieces if piece]
    if len(literals) < 2:
        return False
    memo: dict[tuple[int, int], bool] = {}

    def can_match(index: int, pos: int) -> bool:
        if pos == len(forbidden):
            return True
        if index >= len(literals):
            return False
        key = (index, pos)
        if key in memo:
            return memo[key]
        result = can_match(index + 1, pos)  # skip this piece entirely
        if not result:
            remaining = len(forbidden) - pos
            lengths = [remaining] if remaining < 3 else range(3, remaining + 1)
            for length in lengths:
                if forbidden[pos : pos + length] in literals[index] and can_match(
                    index + 1, pos + length
                ):
                    result = True
                    break
        memo[key] = result
        return result

    return can_match(0, 0)


def _scenario_names_in(node: ast.expr, scenario_set: frozenset[str]) -> set[str]:
    """Canonical scenario names named anywhere inside ``node`` (#196).

    Flattens nested tuple/list/set literals, ``+``-concatenated
    containers, dict keys *and* values, starred elements, and statically
    folded str/bytes pieces (so ``"dense_" + "cluster"`` counts).
    """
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
            names.update(_scenario_names_in(element, scenario_set))
    elif isinstance(node, ast.Dict):
        for key in node.keys:
            if key is not None:
                names.update(_scenario_names_in(key, scenario_set))
        for value in node.values:
            names.update(_scenario_names_in(value, scenario_set))
    elif isinstance(node, ast.Starred):
        names.update(_scenario_names_in(node.value, scenario_set))
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        folded = _static_str(node)
        if folded is not None and folded in scenario_set:
            names.add(folded)
        names.update(_scenario_names_in(node.left, scenario_set))
        names.update(_scenario_names_in(node.right, scenario_set))
    elif isinstance(node, ast.JoinedStr):
        folded = _static_str(node)
        if folded is not None and folded in scenario_set:
            names.add(folded)
    return names


def violations_for_source(source: str, *, converted: bool) -> list[str]:
    """Return literal-reintroduction violations in one benchmarks source text."""
    tree = ast.parse(source)
    docstring_ids = _docstring_constant_ids(tree)
    scenario_set = frozenset(scenario_names())
    violations: list[str] = []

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
            pieces = _str_pieces(node)
            if pieces is not None:
                check_string_pieces(node, pieces)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pieces = _str_pieces(node)
            if pieces is not None:
                check_string_pieces(node, pieces)
            names = _scenario_names_in(node, scenario_set)
            if len(names) >= _MIN_SCENARIO_ENUMERATION:
                violations.append(
                    f"line {node.lineno}: hardcoded scenario enumeration {sorted(names)}; "
                    "use scenario_names()"
                )
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            names = _scenario_names_in(node, scenario_set)
            if len(names) >= _MIN_SCENARIO_ENUMERATION:
                violations.append(
                    f"line {node.lineno}: hardcoded scenario enumeration {sorted(names)}; "
                    "use scenario_names()"
                )
        if isinstance(node, ast.Dict):
            names = _scenario_names_in(node, scenario_set)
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
    return violations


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
            "benchmarks/live_evaluation.py",
            "benchmarks/model_catalog.py",
            "benchmarks/converted/libero_agentic.py",
            "benchmarks/converted/calvin_agentic.py",
            "benchmarks/converted/simpler_agentic.py",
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
        })
        for label, (source, converted) in cases.items():
            with self.subTest(label=label):
                self.assertEqual(violations_for_source(source, converted=converted), [])

    def test_catalog_url_is_pinned(self):
        # The single allowed CATALOG_URL literal pin: a typo in settings.py
        # must fail here even though the discovery tests mock urlopen.
        self.assertEqual(settings.CATALOG_URL, "https://opencode.ai/inference/go/v1/models")
        from benchmarks.model_catalog import CATALOG_URL as catalog_url

        self.assertEqual(catalog_url, settings.CATALOG_URL)


if __name__ == "__main__":
    unittest.main()
