"""Математика через SymPy (символьный калькулятор, не нейросеть). Только для демо.

Каждое правило узнаёт свой тип задачи по тексту, достаёт формулу и считает ответ.
Не узнали тип или формулу — возвращаем None: лучше честно не проверять, чем ошибиться.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                        parse_expr, standard_transformations)

X, Y = sp.symbols("x y", real=True)
_TR = standard_transformations + (implicit_multiplication_application, convert_xor)
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_LOCAL = {"x": X, "y": Y, "e": sp.E, "pi": sp.pi, "log": sp.log, "ln": sp.log, "lg": lambda a: sp.log(a, 10),
          "logb": lambda b, a: sp.log(a, b), "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
          "cot": sp.cot, "exp": sp.exp, "abs": sp.Abs, "I": sp.I}


def _num(s: str) -> Fraction:
    return Fraction(s.replace("−", "-").replace(",", ".").replace(" ", ""))


def prep(s: str) -> str:
    s = re.sub(r"(?<![A-Za-zА-Яа-яЁё])х(?![A-Za-zА-Яа-яЁё])", "x", s)
    s = s.replace("−", "-").replace("–", "-").replace("·", "*").replace("×", "*").replace("∙", "*")
    s = s.replace("÷", "/").replace("π", "pi").replace("√", "sqrt").replace("∞", "oo")
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    # log₂(…) / log₀,₅(…) → logb(основание, …)
    s = re.sub(r"log([₀-₉]+(?:[.,][₀-₉]+)?)\s*\(", lambda m: "logb(" + m.group(1).translate(_SUB).replace(",", ".") + ",", s)
    s = re.sub(r"log_?(\d+(?:\.\d+)?)\s*\(", r"logb(\1,", s)
    s = re.sub(r"\btg\b", "tan", s)
    s = re.sub(r"\bctg\b", "cot", s)
    s = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", lambda m: "**(" + m.group(1).translate(_SUP) + ")", s)
    s = re.sub(r"sqrt\s*(\d+|[a-z])", r"sqrt(\1)", s)
    return s


def expr(s: str, imaginary: bool = False):
    s = prep(s).strip().rstrip(".")
    loc = dict(_LOCAL)
    if imaginary:
        s = re.sub(r"(?<![a-z])i(?![a-z])", "I", s)
    return parse_expr(s, local_dict=loc, transformations=_TR, evaluate=True)


def val(v):
    """SymPy-число → Fraction (если рациональное) или float."""
    v = sp.nsimplify(v) if isinstance(v, sp.Float) and abs(float(v) - round(float(v))) < 1e-12 else v
    if v.is_Rational:
        return Fraction(int(v.p), int(v.q))
    f = complex(sp.N(v, 15))
    if abs(f.imag) > 1e-9:
        raise ValueError("complex")
    return f.real


# граница формулы: точка с пробелом, «в точке», «нүктесінде», «Ответ», «Жауап», «если», «на отрезке»
_END = r"(?=\s+(?:в\s+точке|нүкте|при\s|если|егер|на\s+отрезке|кесіндіс|Ответ|Жауап|и\s+прям|және\s+түзу|функци|болса|теңдеу|теңсіздік|графи)|,\s+(?:найдите|где|мұндағы)|\.\s|\.$|\?|$)"


def _tail(task: str, start: int) -> str:
    m = re.match(r"\s*(.+?)" + _END, task[start:])
    return m.group(1) if m else ""


# ---------------------------------------------------------------- правила

def derivative(task, low):
    if not re.search(r"производн|туынды|f\s*[′']", low):
        return None
    m = re.search(r"f\s*\(x\)\s*=", task)
    if not m:
        return None
    f = expr(_tail(task, m.end()))
    pt = re.search(r"f\s*[′']\s*\(\s*(-?[\d,.−]+)\s*\)", task) or re.search(r"x[₀0]\s*=\s*(-?[\d,.−]+)", task)
    if not pt:
        return None
    return [val(sp.diff(f, X).subs(X, sp.nsimplify(_num(pt.group(1)))))]


def extremum(task, low):
    kind = "max" if re.search(r"максимум|максимум", low) else "min" if re.search(r"минимум", low) else None
    if not kind or not re.search(r"точк|нүкте", low) or re.search(r"значени|мәні", low):
        return None
    m = re.search(r"f\s*\(x\)\s*=", task)
    if not m:
        return None
    f = expr(_tail(task, m.end()))
    d1, d2 = sp.diff(f, X), sp.diff(f, X, 2)
    pts = [p for p in sp.solve(d1, X) if p.is_real and ((d2.subs(X, p) < 0) if kind == "max" else (d2.subs(X, p) > 0))]
    return [val(p) for p in pts] if len(pts) == 1 else None


def tangent(task, low):
    if not re.search(r"касательн|жанама", low) or not re.search(r"oy|ox", low):
        return None
    m = re.search(r"f\s*\(x\)\s*=", task)
    pt = re.search(r"x[₀0]\s*=\s*(-?[\d,.−]+)", task)
    if not m or not pt:
        return None
    f = expr(_tail(task, m.end()))
    a = sp.nsimplify(_num(pt.group(1)))
    k, b = sp.diff(f, X).subs(X, a), f.subs(X, a) - sp.diff(f, X).subs(X, a) * a
    return [val(b)] if re.search(r"oy", low) else ([val(-b / k)] if k != 0 else None)


def integral(task, low):
    m = re.search(r"∫\s*([₀-₉⁻\-−]*[₀-₉]+|-?[\d,.]+)?\s*\^\s*(\(?[^\s]+?\)?)\s+(.+?)\s*d([xt])", task)
    if m and m.group(1):
        a, b, body = m.group(1).translate(_SUB).replace("⁻", "-"), m.group(2).strip("()"), m.group(3)
    else:
        m = re.search(r"∫\s*(.+?)\s*d([xt])\s*(?:от|from)\s*(-?[\d,.−]+)\s*до\s*(-?[\d,.−pπ]+)", task)
        if not m:
            return None
        body, a, b = m.group(1), m.group(3), m.group(4)
    f = expr(body.replace("dt", "").replace("t", "x") if m.group(0).rstrip().endswith("dt") else body)
    return [val(sp.integrate(f, (X, expr(a), expr(b))))]


def limit(task, low):
    m = re.search(r"lim\s*\(?\s*x\s*→\s*([^\s)]+)\s*\)?\s*(.+?)" + _END, task)
    if not m:
        return None
    a = m.group(1).replace("+∞", "oo").replace("∞", "oo").replace("−", "-")
    r = sp.limit(expr(m.group(2)), X, sp.sympify(a) if a not in ("oo", "-oo") else (sp.oo if a == "oo" else -sp.oo))
    return [val(r)] if r.is_finite else None


def _eq_sides(task):
    m = re.search(r"(?:уравнени[ея]|теңдеуді(?:\s+шешіңіз)?|теңдеу)\s*[:\-]?\s*", task, re.I)
    pre = re.match(r"\s*(.+?=.+?)\s+теңдеуін", task)
    if pre:
        body = pre.group(1)
    elif m:
        body = _tail(task, m.end())
    else:
        return None
    if body.count("=") != 1:
        return None
    l, r = body.split("=")
    return expr(l), expr(r)


def equation(task, low):
    if not re.search(r"реши\w* уравнени|теңдеуді шеш|теңдеуін шеш|теңдеудің түбір|корни уравнения|корень уравнения", low):
        return None
    if re.search(r"отрезк|кесінді|сколько корней|неше түбір", low):
        return None
    sides = _eq_sides(task)
    if not sides:
        return None
    l, r = sides
    if l.free_symbols - {X} or r.free_symbols - {X}:
        return None
    sols = sp.solve(sp.Eq(l, r), X)
    good = []
    for s in sols:
        try:
            if not s.is_real:
                continue
            lv, rv = complex(sp.N(l.subs(X, s))), complex(sp.N(r.subs(X, s)))
            if abs(lv.imag) < 1e-9 and abs(rv.imag) < 1e-9 and abs(lv.real - rv.real) < 1e-7:
                good.append(val(s))
        except (TypeError, ValueError):
            pass
    good = sorted(set(good), key=float)
    if not good:
        return None
    if re.search(r"больш|үлкен", low):
        return [good[-1]]
    if re.search(r"меньш|кіші", low):
        return [good[0]]
    return good


def roots_on_segment(task, low):
    if not re.search(r"сколько корней|неше түбір", low):
        return None
    seg = re.search(r"\[\s*(-?[^;\]]+?)\s*;\s*([^\]]+?)\s*\]", task)
    m = re.search(r"([^\s:]*\s*(?:sin|cos|tg|ctg)[^=]*?)=\s*(-?[\d,./−]+)", task)
    if not seg or not m:
        return None
    l, r = expr(m.group(1)), expr(m.group(2))
    sols = sp.solveset(sp.Eq(l, r), X, domain=sp.Interval(expr(seg.group(1)), expr(seg.group(2))))
    return [Fraction(len(sols))] if isinstance(sols, sp.FiniteSet) else None


def inequality(task, low):
    if not re.search(r"неравенств|теңсіздік", low):
        return None
    m = re.search(r"(?:неравенство|теңсіздікті(?:\s+шешіңіз)?)\s*[:\-]?\s*(.+?)" + _END, task, re.I)
    if not m:
        return None
    s = m.group(1)
    op = re.search(r"(≥|≤|>=|<=|>|<)", s)
    if not op:
        return None
    l, r = s[:op.start()], s[op.end():]
    rel = {"≥": sp.Ge, ">=": sp.Ge, "≤": sp.Le, "<=": sp.Le, ">": sp.Gt, "<": sp.Lt}[op.group(1)]
    res = sp.solveset(rel(expr(l), expr(r)), X, domain=sp.S.Reals)
    if isinstance(res, sp.Interval):
        ends = [res.start, res.end]
        return [val(e) for e in ends if e.is_finite]
    return None


def system(task, low):
    if not re.search(r"систем|жүйе", low):
        return None
    m = re.search(r"\{\s*(.+?)\s*\}", task)
    if not m:
        return None
    eqs = [e for e in re.split(r";|\n", m.group(1)) if "=" in e]
    if len(eqs) != 2:
        return None
    sys_ = [sp.Eq(expr(e.split("=")[0]), expr(e.split("=")[1])) for e in eqs]
    sol = sp.solve(sys_, [X, Y], dict=True)
    return [val(sol[0][X]), val(sol[0][Y])] if len(sol) == 1 and X in sol[0] and Y in sol[0] else None


def expression_value(task, low):
    """«Вычислите log₂ 64», «Вычислите √(16) + 2³» — одна формула, вокруг только слова."""
    if not re.search(r"вычисли|есептеңіз|значение выражения|өрнектің мәні", low):
        return None
    m = re.search(r"(?:вычислите|есептеңіз|выражения|өрнектің мәнін табыңыз)\s*:?\s*(.+?)" + _END, task, re.I)
    if not m or re.search(r"∫|lim|x|=|[A-Za-z]{2,}(?<!log)(?<!sin)(?<!cos)", m.group(1).replace("log", "").replace("sin", "").replace("cos", "").replace("tg", "").replace("sqrt", "")):
        return None
    v = expr(m.group(1))
    return [val(v)] if v.is_number else None


def vieta_squares(task, low):
    if not re.search(r"сумм\w* квадратов\w* (?:его )?корней|түбірлерінің квадраттарының қосынды", low):
        return None
    m = re.search(r"(-?\d*\s*x²[^=]*)=\s*0", task)
    if not m:
        return None
    p = sp.Poly(expr(m.group(1)), X)
    if p.degree() != 2:
        return None
    a, b, c = p.all_coeffs()
    return [val((b / a) ** 2 - 2 * c / a)]


def progression(task, low):
    n = re.search(r"(?:первых|алғашқы)\s+(\d+)", low)
    if not n:
        return None
    n = int(n.group(1))
    if re.search(r"арифметическ|арифметикалық", low):
        a1 = re.search(r"a[₁1]\s*=\s*(-?[\d,.−]+)", task)
        d = re.search(r"d\s*=\s*(-?[\d,.−]+)", task)
        if a1 and d and re.search(r"сумм|қосынды", low):
            a, dd = _num(a1.group(1)), _num(d.group(1))
            return [(2 * a + (n - 1) * dd) * n / 2]
    if re.search(r"геометрическ|геометриялық", low):
        b1 = re.search(r"(?:перв\w+ член\w*[^\d−-]*|бірінші мүше\w*[^\d−-]*|b[₁1]\s*=\s*)(-?[\d,.−]+)", task, re.I)
        q = re.search(r"(?:знаменател\w*[^\d−-]*|q\s*=\s*|еселігі[^\d−-]*)(-?[\d,.−]+)", task, re.I)
        if b1 and q and re.search(r"сумм|қосынды", low):
            b, qq = _num(b1.group(1)), _num(q.group(1))
            return [b * n if qq == 1 else b * (qq ** n - 1) / (qq - 1)]
    return None


def _nums(task):
    return [_num(x) for x in re.findall(r"-?\d+(?:[.,]\d+)?", task.replace("−", "-"))]


def combinatorics(task, low):
    if not re.search(r"сколькими способами|неше тәсілмен", low):
        return None
    ns = [int(v) for v in _nums(task) if v.denominator == 1]
    if len(ns) != 2:
        return None
    n, k = max(ns), min(ns)
    if re.search(r"порядок[^.]*не важен|рет[^.]*маңызды (?:емес|болмаса)", low):
        return [Fraction(math.comb(n, k))]
    if re.search(r"порядок[^.]*важен|рет[^.]*маңызды", low):
        return [Fraction(math.perm(n, k))]
    if re.search(r"выбрать|таңдау", low) and not re.search(r"порядок|рет|должност|мест|лауазым|орын", low):
        return [Fraction(math.comb(n, k))]
    return None


def probability(task, low):
    if not re.search(r"вероятност|ықтималдық", low):
        return None
    p = re.search(r"вероятност\w*[^\d]{0,45}?(\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?)|ықтималдығ\w*\s+(\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?)|(\d+(?:[.,]\d+)?)\s+ықтималдықпен", task, re.I)
    if not p:
        return None
    ps = (p.group(1) or p.group(2) or p.group(3)).replace(" ", "")
    pv = Fraction(ps.split("/")[0].replace(",", ".")) / Fraction(ps.split("/")[1]) if "/" in ps else _num(ps)
    if not 0 < pv < 1:
        return None
    ex = re.search(r"ровно\s+(\d+)\s+успех\w*\s+в\s+(\d+)", low) or re.search(r"(\d+)\s+(?:тәуелсіз\s+)?сынақта\w*\s+дәл\s+(\d+)", low)
    if ex:
        k, n = (int(ex.group(1)), int(ex.group(2))) if "ровно" in ex.group(0) else (int(ex.group(2)), int(ex.group(1)))
        return [math.comb(n, k) * pv ** k * (1 - pv) ** (n - k)]
    if re.search(r"хотя бы од|кем дегенде бір|ең болмағанда бір", low):
        ints = [v for v in _nums(task) if v.denominator == 1 and v > 1]
        if len(ints) == 1:
            return [1 - (1 - pv) ** int(ints[0])]
    return None


def price_changes(task, low):
    if not re.search(r"повысили|снизили|көтерді|төмендетті|арттырды|азайтты", low):
        return None
    pct = re.findall(r"(\d+(?:[.,]\d+)?)\s*%", task)
    base = [v for v in re.findall(r"(\d+(?:[.,]\d+)?)(?!\s*%|\d)", task.replace(" ", "")) if v not in pct]
    if len(pct) != 2 or len(base) != 1:
        return None
    signs = re.findall(r"повысили|снизили|көтерді|төмендетті|арттырды|азайтты", low)
    if len(signs) != 2:
        return None
    v = _num(base[0])
    for sgn, p in zip(signs, pct):
        v *= 1 + (_num(p) / 100 if sgn in ("повысили", "көтерді", "арттырды") else -_num(p) / 100)
    return [v]


def vectors_cos(task, low):
    if not re.search(r"косинус\w* угла между векторами|векторлар\w* арасындағы бұрыштың косинус", low):
        return None
    vs = re.findall(r"\(\s*(-?[\d,.−]+)\s*;\s*(-?[\d,.−]+)\s*(?:;\s*(-?[\d,.−]+)\s*)?\)", task)
    if len(vs) != 2:
        return None
    a, b = [[float(_num(c)) for c in v if c] for v in vs]
    if len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b))
    return [dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))]


def determinant(task, low):
    if not re.search(r"определител|анықтауыш", low):
        return None
    rows = re.findall(r"\(\s*(-?[\d−]+(?:\s*;\s*-?[\d−]+)+)\s*\)", task)
    mat = [[_num(c) for c in r.split(";")] for r in rows]
    if not mat or any(len(r) != len(mat) for r in mat):
        return None
    return [val(sp.Matrix(mat).det())]


def complex_modulus(task, low):
    if not re.search(r"модул\w* комплексн|комплекс сан\w* модул", low):
        return None
    m = re.search(r"z\s*=\s*([()\d\s+\-−i^.,*·]+?)(?=\s+[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]|[.,]\s|$)", task)
    if not m:
        return None
    return [val(sp.Abs(sp.expand(expr(m.group(1), imaginary=True))))]


def area_between(task, low):
    if not re.search(r"площад\w* фигуры|фигураның ауданы", low):
        return None
    fs = re.findall(r"y\s*=\s*([0-9x()+\-−*/^²³·.\s]+?)(?=\s+(?:и|және|графи)\b|\s*[.,]\s|\s*[.,]?$)", task)
    if len(fs) != 2:
        return None
    f, g = expr(fs[0]), expr(fs[1])
    pts = sorted(p for p in sp.solve(sp.Eq(f, g), X) if p.is_real)
    if len(pts) != 2:
        return None
    return [val(abs(sp.integrate(f - g, (X, pts[0], pts[1]))))]


RULES = [derivative, extremum, tangent, integral, limit, roots_on_segment, inequality, system,
         vieta_squares, progression, combinatorics, probability, price_changes, vectors_cos,
         determinant, complex_modulus, area_between, equation, expression_value]


def solve_math(task: str):
    low = task.lower()
    for rule in RULES:
        try:
            r = rule(task, low)
        except Exception:   # noqa: BLE001 — непонятная формула = не решаем
            r = None
        if r:
            return r
    return None
