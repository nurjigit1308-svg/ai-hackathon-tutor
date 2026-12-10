"""Решатель типовых школьных задач обычным кодом (не нейросеть). Только для демо.

Когда ученик вводит свою задачу, верного ответа у репетитора нет. Для типовых задач
(выражения, дроби, линейные и квадратные уравнения, проценты, Пифагор, простые
формулы физики) ответ можно вычислить точно — тогда репетитор говорит «верно» или
разбирает ошибку. Если задача не распознана, solve() возвращает None.
"""

from __future__ import annotations

import ast
import math
import re
from fractions import Fraction

Num = Fraction | float


# ---------- выражения и многочлены от x ----------

class Poly(dict):
    """Многочлен от x: {степень: коэффициент}."""

    @staticmethod
    def const(c):
        return Poly({0: c})

    def deg(self):
        return max([k for k, v in self.items() if v != 0], default=0)

    def __add__(self, o):
        r = Poly(self)
        for k, v in o.items():
            r[k] = r.get(k, 0) + v
        return r

    def __neg__(self):
        return Poly({k: -v for k, v in self.items()})

    def __sub__(self, o):
        return self + (-o)

    def __mul__(self, o):
        r = Poly()
        for a, x in self.items():
            for b, y in o.items():
                r[a + b] = r.get(a + b, 0) + x * y
        return r


def _ev(node) -> Poly:
    if isinstance(node, ast.Expression):
        return _ev(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Poly.const(Fraction(str(node.value)))
    if isinstance(node, ast.Name) and node.id == "x":
        return Poly({1: Fraction(1)})
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ev(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            r = a * b
            if r.deg() > 2:
                raise ValueError
            return r
        if isinstance(node.op, ast.Div):
            if b.deg() != 0 or b.get(0, 0) == 0:
                raise ValueError
            return Poly({k: v / b[0] for k, v in a.items()})
        if isinstance(node.op, ast.Pow):
            if b.deg() != 0 or b.get(0, 0).denominator != 1 or not 0 <= b[0] <= 3:
                raise ValueError
            r = Poly.const(Fraction(1))
            for _ in range(int(b[0])):
                r = r * a
            if r.deg() > 2:
                raise ValueError
            return r
    raise ValueError


def _prep(s: str) -> str:
    s = s.replace("−", "-").replace("–", "-").replace("·", "*").replace("×", "*").replace("∙", "*")
    s = s.replace(":", "/").replace("÷", "/").replace("²", "^2").replace("³", "^3").replace("^", "**")
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    s = re.sub(r"(\d)\s*(x|\()", r"\1*\2", s)
    s = re.sub(r"(\)|x)\s*(\(|\d|x)", r"\1*\2", s)
    return s


def _poly(expr: str) -> Poly | None:
    try:
        return _ev(ast.parse(_prep(expr).strip(), mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError, RecursionError):
        return None


_MATH = r"(?<![A-Za-zА-Яа-яЁё])[0-9x(](?:[0-9x\s+\-−–*/:÷·×∙().,²³^]*[0-9x)²³])?"
_CYR_X = re.compile(r"(?<![A-Za-zА-Яа-яЁё])х(?![A-Za-zА-Яа-яЁё])")


def _alone(task: str, span: tuple[int, int]) -> bool:
    """Вся задача — это одно выражение/уравнение: вокруг нет других чисел, формул и функций."""
    rest = task[:span[0]] + " " + task[span[1]:]
    rest = re.sub(r"(?i)\bx\b", " ", rest)
    return not re.search(r"[0-9A-Za-z√π∫|\[\];=₀-₉⁰-⁹]", rest)


def _expression(task: str):
    """«Вычислите 2/3 + 1/4» → 11/12."""
    if not re.search(r"(?i)вычисл|есепте|значени|мәнін|чему равн|неге тең|найдите|табыңыз", task):
        return None
    t = _CYR_X.sub("x", task)
    best = None
    for m in re.finditer(_MATH, t):
        e = m.group(0)
        if "x" in e or not re.search(r"[+\-−–*/:÷·×∙^²³]", e) or len(re.findall(r"\d+", e)) < 2:
            continue
        if best is None or len(e) > len(best.group(0)):
            best = m
    if best is None or not _alone(t, best.span()):
        return None
    p = _poly(best.group(0))
    return [p.get(0, Fraction(0))] if p is not None and p.deg() == 0 else None


def _equation(task: str):
    """«Решите уравнение 3(x − 2) = x + 4» → [5]; квадратное → корни."""
    if not re.search(r"(?i)уравнен|теңдеу", task):
        return None
    t = _CYR_X.sub("x", task)
    m = re.search(rf"({_MATH})\s*=\s*({_MATH})", t)
    if not m or "x" not in m.group(0) or not _alone(t, m.span()):
        return None
    left, right = _poly(m.group(1)), _poly(m.group(2))
    if left is None or right is None:
        return None
    p = left - right
    a, b, c = p.get(2, 0), p.get(1, 0), p.get(0, 0)
    if a == 0:
        return [-c / b] if b != 0 else None
    d = b * b - 4 * a * c
    if d < 0:
        return None
    r = math.isqrt(d.numerator) if d.denominator == 1 and d >= 0 else None
    sq = Fraction(r) if r is not None and r * r == d else math.sqrt(d)
    roots = sorted({(-b - sq) / (2 * a), (-b + sq) / (2 * a)})
    low = task.lower()
    if re.search(r"больш|үлкен", low):
        return [roots[-1]]
    if re.search(r"меньш|кіші", low):
        return [roots[0]]
    return roots


# ---------- текстовые задачи ----------

_N = r"(\d+(?:[.,]\d+)?)"


def _f(s: str) -> Fraction:
    return Fraction(s.replace(",", "."))


def _word(task: str):
    t = task.replace("−", "-")
    low = t.lower()
    nums = [_f(x) for x in re.findall(_N, t)]
    # Пифагор: даны катеты, найти гипотенузу
    if re.search(r"катет", low) and re.search(r"найд\w*\s+гипотенуз|гипотенуз\w*\s+(?:табыңыз|тап)|чему равна гипотенуз", low) and len(nums) == 2:
        return [math.sqrt(float(nums[0] ** 2 + nums[1] ** 2))]
    # Цена после скидки
    pct = re.search(_N + r"\s*%", t)
    if pct and len(nums) == 2 and re.search(r"скидк|жеңілдік", low) and re.search(r"после|кейін|сейчас|теперь|новая|стал", low):
        p = _f(pct.group(1))
        price = next((n for n in nums if n != p), None)
        if price is not None:
            return [price * (1 - p / 100)]
    # Закон Ома: I = U / R
    u = re.search(_N + r"\s*В\b", t)
    r = re.search(_N + r"\s*Ом\b", t)
    if u and r and len(nums) == 2 and re.search(r"сил[ауы] тока|ток күш", low):
        return [_f(u.group(1)) / _f(r.group(1))]
    # Импульс p = m·v
    m = re.search(_N + r"\s*кг\b", t)
    v = re.search(_N + r"\s*м/с", t)
    if m and v and len(nums) == 2 and re.search(r"импульс", low):
        return [_f(m.group(1)) * _f(v.group(1))]
    # Давление p = F / S
    f = re.search(_N + r"\s*Н\b", t)
    s = re.search(_N + r"\s*м²", t)
    if f and s and len(nums) == 2 and re.search(r"давлен|қысым", low):
        return [_f(f.group(1)) / _f(s.group(1))]
    # Плотность ρ = m / V (в тех единицах, что даны)
    mm = re.search(_N + r"\s*(?:г|кг)\b", t)
    vv = re.search(_N + r"\s*(?:см³|м³|см3|м3)", t)
    if mm and vv and len(nums) == 2 and re.search(r"плотност|тығыздығ", low):
        return [_f(mm.group(1)) / _f(vv.group(1))]
    # Скорость v = s / t (км и часы)
    km = re.search(_N + r"\s*км\b", t)
    h = re.search(_N + r"\s*(?:ч\b|час|сағ)", t)
    if km and h and len(nums) == 2 and re.search(r"скорост|жылдамдығ", low):
        return [_f(km.group(1)) / _f(h.group(1))]
    # Количество теплоты Q = c·m·Δt
    c = re.search(r"c\s*=\s*" + _N, t)
    tt = re.search(_N + r"\s*(?:°\s*[CС])?\s*(?:до|-?ден|-?дан|-?тен|-?тан)\s*" + _N, t)
    if c and m and tt and len(nums) == 4 and re.search(r"теплот|жылу", low):
        q = _f(c.group(1)) * _f(m.group(1)) * abs(_f(tt.group(2)) - _f(tt.group(1)))
        return [q / 1000 if "кДж" in t else q]
    # Площадь треугольника S = a·h / 2
    if re.search(r"площад\w* треугольник|үшбұрыштың ауданы", low) and re.search(r"высот|биіктіг", low) and len(nums) == 2:
        return [nums[0] * nums[1] / 2]
    # Сумма углов n-угольника
    n = re.search(r"(\d+)\s*-?\s*(?:угольник|бұрыш)", low)
    if n and len(nums) == 1 and re.search(r"сумм\w* углов|бұрыштарының қосындысы", low):
        return [Fraction(180) * (int(n.group(1)) - 2)]
    return None


def _extra():
    """Расширенные решатели на SymPy; если библиотеки нет — работаем только с простыми правилами."""
    out = []
    for name, fn in (("app.solver_math", "solve_math"), ("app.solver_phys", "solve_phys"), ("app.solver_more", "solve_more"), ("app.solver_basic", "solve_basic")):
        try:
            out.append(getattr(__import__(name, fromlist=[fn]), fn))
        except ImportError:
            pass
    return out


_EXTRA = None


def solve(task: str):
    """Список верных значений (обычно одно; у квадратного уравнения — оба корня) или None."""
    global _EXTRA
    if _EXTRA is None:
        _EXTRA = _extra()
    for f in (_word, _equation, _expression, *_EXTRA):
        try:
            r = f(task)
        except (ValueError, ZeroDivisionError, ArithmeticError):
            r = None
        if r:
            return r
    return None


# ---------- запись и сравнение ответов ----------

def fmt(v: Num) -> str:
    if isinstance(v, str):   # «S:11111011» — ответ-строка (двоичное число, код)
        return v[2:]
    if isinstance(v, Fraction):
        if v.denominator == 1:
            return str(v.numerator)
        d = v.denominator
        for k in (2, 5):
            while d % k == 0:
                d //= k
        if d != 1 and v.denominator <= 100:   # 11/12 — дробью; 1413/50 — десятичной: 28.26
            return f"{v.numerator}/{v.denominator}"
        v = float(v)
    r = round(v, 3)
    return str(int(r)) if r == int(r) else str(r)


def fmt_all(vals) -> str:
    return "; ".join(fmt(v) for v in vals)


_SNUM = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def numbers(text: str) -> list[float]:
    out = []
    for s in _SNUM.findall(str(text).replace("−", "-")):
        s = s.replace(",", ".").replace(" ", "")
        try:
            if "/" in s:
                a, b = s.split("/")
                out.append(float(a) / float(b))
            else:
                out.append(float(s))
        except (ValueError, ZeroDivisionError):
            pass
    return out


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.01, 0.005 * abs(b))


_STEPS = [(r"до\s+целых|бүтін\s+сан\w*\s+дейін|бүтінге|бүтін санға", 1.0), (r"до\s+десятых|ондыққа|ондық\w*\s+дейін", 0.1),
          (r"до\s+сотых|жүздікке|жүздік\w*\s+дейін", 0.01), (r"до\s+тысячных|мыңдыққа|мыңдық\w*\s+дейін", 0.001)]


def round_step(task: str) -> float | None:
    """Шаг округления, который просит условие («округлите до десятых» → 0,1)."""
    low = str(task).lower()
    for rx, step in _STEPS:
        if re.search(rx, low):
            return step
    return None


def matches(student: str, correct_vals, step: float | None = None) -> bool:
    """Ответ ученика совпадает с верным: числа те же; при округлении — с точностью до шага."""
    if any(isinstance(v, str) for v in correct_vals):
        clean = lambda s: re.sub(r"[\s₀-₉]", "", str(s)).upper().lstrip("0") or "0"
        return [clean(student)] == [clean(fmt(v)) for v in correct_vals]
    want = [float(v) for v in correct_vals]
    got = numbers(student)
    if len(got) != len(want):
        return False
    close = (lambda a, b: abs(a - b) <= step / 2 + 1e-9 + 0.005 * step) if step else _close
    return all(any(close(g, w) for g in got) for w in want) and all(any(close(g, w) for w in want) for g in got)


def same_answer(student: str, correct: str) -> bool:
    """Для уроков из библиотеки: верный ответ задан строкой."""
    want = numbers(correct)
    if want:
        return matches(student, want)
    norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower().replace("ё", "е"))
    return norm(student) == norm(correct)
