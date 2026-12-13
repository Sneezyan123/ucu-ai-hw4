"""Exact calculator tool: runs the short Python program WRITTEN BY THE MODEL.

The tool knows nothing about the problem: it only receives the model's code.
Semantics differ from plain Python in four school-maths ways:
  * `/` is exact (6/3 -> 2, 926/1000 -> 463/500), there is no float error;
  * decimal literals are exact (0.1 + 0.2 == 0.3);
  * roots are exact (256 ** 0.5 -> 16), an irrational root is an error;
  * round() rounds half up, as taught at school (Python rounds half to even).
Output format: a program containing decimal literals prints a decimal, a program
with only integers prints an integer or a reduced fraction (the convention of
train.csv: "926 : 1000" -> 463/500 but "1,012 : 1000" -> 0.001012).
"""
import ast
import math
import re
import sys
from fractions import Fraction

MAX_STEPS = 20_000
MAX_BITS = 4_000


def _simplify(x):
    return int(x) if isinstance(x, Fraction) and x.denominator == 1 else x


def _div(a, b):
    return _simplify(Fraction(a) / Fraction(b))


def _root(n, k):
    """Exact k-th root of a natural number, e.g. 256 ** 0.5 = 16."""
    r = round(n ** (1 / k))
    if n < 0 or r ** k != n:
        raise ValueError("irrational root")
    return r


def _pow(a, b):
    a, b = Fraction(a), Fraction(b)
    if abs(b) > 200 or b.denominator > 10 or a.numerator.bit_length() > 200:
        raise ValueError("power too large")
    if b.denominator > 1:
        a = Fraction(_root(a.numerator, b.denominator), _root(a.denominator, b.denominator))
    return _simplify(a ** b.numerator)


def _mul(a, b):
    if not all(isinstance(x, (int, Fraction)) for x in (a, b)):
        raise TypeError("only numbers can be multiplied")
    r = _simplify(a * b)
    if Fraction(r).numerator.bit_length() > MAX_BITS:
        raise ValueError("number too large")
    return r


def _round(x, n=0):
    scale = Fraction(10) ** n
    return _simplify(Fraction(math.floor(Fraction(x) * scale + Fraction(1, 2))) / scale)


def _range(*a):
    r = range(*a)
    if len(r) > MAX_STEPS:
        raise ValueError("range too long")
    return r


SAFE = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "int": int, "range": _range,
    "round": _round, "sorted": sorted, "list": list, "set": set, "divmod": divmod, "str": str,
    "enumerate": enumerate, "zip": zip, "all": all, "any": any, "bool": bool,
    "float": lambda x: _simplify(Fraction(x)), "Fraction": lambda a, b=1: _div(a, b),
    "Decimal": lambda x: _simplify(Fraction(x)),
    "gcd": math.gcd, "lcm": math.lcm, "isqrt": math.isqrt, "floor": math.floor, "ceil": math.ceil,
}
MATH = {"gcd", "lcm", "isqrt", "floor", "ceil", "sqrt", "prod"}
ATTRS = {"append", "numerator", "denominator"} | MATH
ALLOWED = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
    ast.Call, ast.keyword, ast.List, ast.Tuple, ast.Set, ast.Subscript, ast.Slice, ast.Attribute,
    ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.comprehension, ast.For, ast.While, ast.If,
    ast.IfExp, ast.Break, ast.Continue, ast.Pass, ast.Import, ast.ImportFrom, ast.alias,
)


class _Math:
    gcd, lcm, isqrt, prod = math.gcd, math.lcm, math.isqrt, math.prod
    floor, ceil = math.floor, math.ceil

    @staticmethod
    def sqrt(x):
        return _pow(x, Fraction(1, 2))


class _Exact(ast.NodeTransformer):
    """Rewrite literals and operators to exact arithmetic; reject everything unsafe."""

    def __init__(self, src):
        self.src, self.decimal = src, False

    def visit(self, node):
        if not isinstance(node, ALLOWED):
            raise ValueError(f"not allowed: {type(node).__name__}")
        return super().visit(node)

    def visit_Import(self, node):
        return ast.Pass()

    visit_ImportFrom = visit_Import

    def visit_Name(self, node):
        if node.id.startswith("_"):
            raise ValueError("not allowed: private name")
        return node

    def visit_Attribute(self, node):
        if node.attr not in ATTRS:
            raise ValueError(f"not allowed: .{node.attr}")
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, float):
            self.decimal = True
            text = ast.get_source_segment(self.src, node)
            return self._call("_lit", [ast.Constant(text)])
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        name = {ast.Div: "_div", ast.Pow: "_pow", ast.Mult: "_mul"}.get(type(node.op))
        return self._call(name, [node.left, node.right]) if name else node

    def visit_AugAssign(self, node):
        load = ast.Name(node.target.id, ast.Load())
        return self.visit(ast.Assign([node.target], ast.BinOp(load, node.op, node.value)))

    @staticmethod
    def _call(name, args):
        return ast.Call(ast.Name(name, ast.Load()), args, [])


def _limited_exec(code, env):
    steps = 0

    def trace(frame, event, arg):
        nonlocal steps
        steps += 1
        if steps > MAX_STEPS:
            raise TimeoutError("too many steps")
        return trace

    old = sys.gettrace()
    sys.settrace(trace)
    try:
        exec(code, env)
    finally:
        sys.settrace(old)


def format_number(x, decimal=False):
    """Canonical competition format: 1220, 17.7, 9/10."""
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    if decimal:
        den, k = x.denominator, 0
        while den % 10 == 0 or den % 2 == 0 or den % 5 == 0:
            x, k = x * 10, k + 1
            den = x.denominator
            if den == 1:
                digits = str(abs(x.numerator)).rjust(k + 1, "0")
                return ("-" if x < 0 else "") + digits[:-k] + "." + digits[-k:]
    return f"{x.numerator}/{x.denominator}"


def _last_value(tree, env):
    """Like a notebook cell: without `answer` and print() the result is the last assigned variable."""
    last = tree.body[-1] if tree.body else None
    if isinstance(last, ast.Assign) and isinstance(last.targets[0], ast.Name):
        return env.get(last.targets[0].id)
    return None


def run_program(src):
    """Execute a model-written program; return (canonical answer | None, error | None)."""
    printed = []

    def _print(*args, **_):
        printed.extend(args)

    try:
        tree = ast.parse(src)
        rewriter = _Exact(src)
        tree = ast.fix_missing_locations(rewriter.visit(tree))
        env = dict(SAFE, math=_Math, print=_print, _div=_div, _pow=_pow, _mul=_mul,
                   _lit=lambda t: _simplify(Fraction(t)), __builtins__={})
        _limited_exec(compile(tree, "<model>", "exec"), env)
        value = env.get("answer", printed[-1] if printed else _last_value(tree, env))
        if isinstance(value, str):
            value = Fraction(value)
        if value is None or isinstance(value, bool) or not isinstance(value, (int, Fraction)):
            return None, "no numeric answer"
        return format_number(value, rewriter.decimal), None
    except Exception as e:  # any failure of model-written code is a wrong answer, not a crash
        return None, f"{type(e).__name__}: {e}"


_CODE = re.compile(r"```(?:python|py)?\s*\n?(.*?)(?:```|$)", re.S)


def extract_code(text):
    m = _CODE.findall(text)
    return (m[-1] if m else text).strip()


_NUM = re.compile(r"[-−]?\d[\d\s ]*(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def parse_text_answer(text):
    """Read the number after the last 'Відповідь:' and only normalise its notation."""
    tail = re.split(r"[Вв]ідповідь\s*\**\s*:?", text)[-1] if re.search("[Вв]ідповідь", text) else text
    nums = _NUM.findall(tail)
    if not nums:
        return None
    raw = nums[0] if re.search("[Вв]ідповідь", text) else nums[-1]
    raw = re.sub(r"\s", "", raw).replace("−", "-").replace(",", ".")
    try:
        if "/" in raw:
            a, b = raw.split("/")
            return format_number(Fraction(a) / Fraction(b))
        return format_number(Fraction(raw), decimal=True)
    except (ValueError, ZeroDivisionError):
        return None
