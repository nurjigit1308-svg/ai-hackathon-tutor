"""Базовая школьная программа 5–9 классов в свободной формулировке ученика. Только для демо.

Срабатывает после правил под формулировки наших данных. Каждое правило требует ровно
те величины, которые нужны формуле; лишнее число в условии — правило молчит.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

import sympy as sp

from app.solver_math import X, expr, val
from app.solver_more import formulas, molar

N = r"(\d+(?:[.,]\d+)?)"
_LET = "A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі"


def f(s):
    return Fraction(str(s).replace(",", ".").replace("−", "-"))


def nums(t):
    return [f(x) for x in re.findall(r"\d+(?:[.,]\d+)?", t)]


def has(low, *ws):
    return any(re.search(w, low) for w in ws)


def q(t, unit, scale=1):
    return [f(m) * scale for m in re.findall(N + r"\s*(?:" + unit + r")(?![" + _LET + "²³/])", t)]


def one(t, unit, scale=1):
    v = q(t, unit, scale)
    return v[0] if len(v) == 1 else None


def g_of(t):
    m = re.search(r"g\s*=\s*" + N, t)
    return f(m.group(1)) if m else Fraction(98, 10)


# ---------------------------------------------------------------- математика

def pythagoras_leg(t, low):
    if not has(low, r"гипотенуз") or not has(low, r"(?:другой|второй|найдите|найди)\s+катет|катетін\s+табыңыз|екінші катет"):
        return None
    c = re.search(r"гипотенуз\w*\s*(?:равна\s*|=\s*|)" + N, low) or re.search(N + r"\s*(?:см\s*)?гипотенуз", low)
    ns = nums(t)
    if not c or len(ns) != 2:
        return None
    hyp = f(c.group(1))
    leg = [n for n in ns if n != hyp]
    if len(leg) != 1 or leg[0] >= hyp:
        return None
    return [math.sqrt(float(hyp ** 2 - leg[0] ** 2))]


def percent_of(t, low):
    m = re.search(N + r"\s*%\s*(?:от|из)\s*(?:числа\s*)?" + N, t) or re.search(N + r"\s*-?\s*(?:дің|тің|нің|ден|тен|нен)\s+" + N + r"\s*%", t)
    if not m or len(nums(t)) != 2:
        return None
    if "%" in t[m.start():m.end()].split()[0] or re.match(N + r"\s*%", t[m.start():]):
        p, base = f(m.group(1)), f(m.group(2))
    else:
        base, p = f(m.group(1)), f(m.group(2))
    return [base * p / 100]


def gcd_lcm(t, low):
    ns = [int(n) for n in nums(t) if n.denominator == 1]
    if len(ns) < 2:
        return None
    if has(low, r"\bнод\b|наибольш\w* общ\w* делител|еүоб|ең үлкен ортақ бөлгіш"):
        return [Fraction(math.gcd(*ns))]
    if has(low, r"\bнок\b|наименьш\w* общ\w* кратн|екоe|екое|ең кіші ортақ еселік"):
        return [Fraction(math.lcm(*ns))]
    return None


def mean(t, low):
    if not has(low, r"средн\w* арифметическ|арифметикалық орта"):
        return None
    ns = nums(t)
    return [sum(ns) / len(ns)] if len(ns) >= 2 else None


def _pi(t):
    m = re.search(r"π\s*[=≈]\s*" + N, t)
    return f(m.group(1)) if m else None


def shapes(t, low):
    ns = [n for n in nums(t)]
    pi = _pi(t)
    if pi is not None:
        ns = [n for n in ns if n != pi]
    area, per = has(low, r"площад|аудан"), has(low, r"периметр")
    if not (area or per):
        return None
    if has(low, r"прямоугольник|тіктөртбұрыш") and not has(low, r"треугольник|үшбұрыш") and len(ns) == 2:
        return [ns[0] * ns[1]] if area else [2 * (ns[0] + ns[1])]
    if has(low, r"квадрат") and len(ns) == 1:
        return [ns[0] ** 2] if area else [4 * ns[0]]
    if has(low, r"круг|шеңбер|дөңгелек") and len(ns) == 1:
        r = ns[0] / 2 if has(low, r"диаметр") else ns[0]
        p = pi if pi is not None else None
        if area:
            return [p * r * r] if p is not None else [math.pi * float(r * r)]
    if has(low, r"окружност|шеңбердің ұзындығ") and len(ns) == 1 and has(low, r"длин|ұзындығ"):
        r = ns[0] / 2 if has(low, r"диаметр") else ns[0]
        return [2 * pi * r] if pi is not None else [2 * math.pi * float(r)]
    return None


_FORM = r"[0-9x()+\-−*/·×:^²³√π°.,=\s]|log[₀-₉]*|sin|cos|tg|ctg|lg|ln"


def bare_formula(t, low):
    """Задача — одна формула и слова-инструкции: «2x + 5 = 17», «√144 + 3²», «log₂ 32», «sin 30°»."""
    s = re.sub(r"(?<![" + _LET + r"])х(?![" + _LET + r"])", "x", t)
    spans = [m for m in re.finditer(r"((?:" + _FORM + r")+)", s.replace("?", " ")) if re.search(r"\d", m.group(1))]
    if len(spans) != 1:
        return None
    m = spans[0]
    body = m.group(1).strip(" .,:")
    rest = (s[:m.start()] + " " + s[m.end():])
    if re.search(r"\d", rest) or not re.search(r"\d", body) or len(re.findall(r"[" + _LET + r"]{2,}", rest)) > 6:
        return None
    if re.search(r"[A-Za-z]", re.sub(r"log|sin|cos|tg|ctg|lg|ln|x", "", body)):
        return None
    if not re.search(r"[+\-−*/·×:^²³√=]|log|sin|cos|tg", body):
        return None
    b = re.sub(r"log([₀-₉]+)\s+(\d+(?:[.,]\d+)?)", r"log\1(\2)", body)
    b = re.sub(r"(sin|cos|tg|ctg)\s*(\d+(?:[.,]\d+)?)\s*°", r"\1(\2*pi/180)", b)
    b = re.sub(r"(\d+(?:[.,]\d+)?)\s*°", r"(\1*pi/180)", b)
    b = re.sub(r"√\s*(\d+)", r"sqrt(\1)", b)
    b = b.replace(":", "/")
    if b.count("=") == 1:
        l, r = b.split("=")
        if not l.strip() or not r.strip():
            # «2^10 =» — просто вычислить
            e = expr(l or r)
            return [val(e)] if e.is_number else None
        L, R = expr(l), expr(r)
        if (L - R).free_symbols != {X}:
            return None
        sols = sorted({val(z) for z in sp.solve(sp.Eq(L, R), X) if z.is_real}, key=float)
        if sols and re.search(r"больш|үлкен", low):
            return [sols[-1]]
        if sols and re.search(r"меньш|кіші", low):
            return [sols[0]]
        return sols or None
    if "=" in b or "x" in b:
        return None
    e = expr(b)
    return [val(e)] if e.is_number else None


def derivative_y(t, low):
    if not has(low, r"производн|туынды"):
        return None
    m = re.search(r"y\s*=\s*(.+?)\s+(?:при|в точке|нүктесінде)\s*x\s*[₀0]?\s*=\s*(-?\d+(?:[.,]\d+)?)", t)
    if not m:
        return None
    return [val(sp.diff(expr(m.group(1)), X).subs(X, sp.nsimplify(f(m.group(2)))))]


# ---------------------------------------------------------------- физика

def physics_basic(t, low):
    m_, v_ = one(t, "кг") or one(t, "г", Fraction(1, 1000)), (q(t, r"м/с(?![²2])") + q(t, r"км/ч|км/сағ", Fraction(10, 36)))
    F, s_, h_ = one(t, "Н"), one(t, r"м"), one(t, r"м")
    a_ = q(t, r"м/с²|м/с2")
    tt = q(t, r"с|сек") + q(t, r"мин", 60) + q(t, r"ч|час|сағ", 3600)
    U, I = one(t, "В"), one(t, "А")
    E, k = one(t, "Дж"), None
    n_all = len(nums(t)) - (1 if re.search(r"g\s*=", t) else 0)
    if has(low, r"работ|жұмыс") and F and s_ and n_all == 2:
        return [F * s_]
    if has(low, r"работ|жұмыс") and m_ and h_ and n_all == 2 and has(low, r"подня|поднима|высот|көтер|биіктік"):
        return [m_ * g_of(t) * h_]
    if has(low, r"скорост|жылдамдық") and s_ and len(tt) == 1 and n_all == 2 and not v_:
        return [s_ / tt[0]]
    if has(low, r"\bвес\b|весит|салмағ") and m_ and n_all == 1:
        return [m_ * g_of(t)]
    if has(low, r"кинетическ|кинетикалық") and m_ and len(v_) == 1 and n_all == 2:
        return [m_ * v_[0] ** 2 / 2]
    if has(low, r"потенциальн|потенциалдық") and m_ and h_ and n_all == 2:
        return [m_ * g_of(t) * h_]
    if has(low, r"\bпуть\b|расстояни|\bжол\b|қашықтық") and len(v_) == 1 and len(tt) == 1 and n_all == 2:
        return [v_[0] * tt[0]]
    if has(low, r"\bвремя\b|уақыт") and len(v_) == 1 and s_ and n_all == 2:
        return [s_ / v_[0]]
    if has(low, r"\bсил\w*|күш") and m_ and len(a_) == 1 and n_all == 2 and not has(low, r"тока|ток"):
        return [m_ * a_[0]]
    if has(low, r"ускорени|үдеу") and F and m_ and n_all == 2 and not has(low, r"трени|үйкеліс"):
        return [F / m_]
    if has(low, r"мощност|қуат") and U and I and n_all == 2:
        return [U * I]
    if has(low, r"мощност|қуат") and E and len(tt) == 1 and n_all == 2:
        return [E / tt[0]]
    if has(low, r"заряд") and I and len(tt) == 1 and n_all == 2:
        return [I * tt[0]]
    return None


# ---------------------------------------------------------------- химия

def chem_basic(t, low):
    fs = formulas(t)
    if len(fs) != 1:
        return None
    M = Fraction(molar(fs[0])).limit_denominator(100)
    g = q(t, r"г")
    n = q(t, r"моль")
    if has(low, r"сколько моль|количеств\w* веществ|неше моль|зат мөлшер") and len(g) == 1 and not n:
        return [g[0] / M]
    if has(low, r"масс|массасын") and len(n) == 1 and not g:
        return [n[0] * M]
    if has(low, r"объ[её]м|көлем") and len(n) == 1 and has(low, r"н\.\s*у|қ\.\s*ж|нормальн|қалыпты"):
        return [n[0] * Fraction(224, 10)]
    return None


def chem_volume_named(t, low):
    """«2 моль кислорода при н.у.» — без формулы, газ назван словом."""
    if not has(low, r"объ[её]м|көлем") or not has(low, r"н\.\s*у|қ\.\s*ж|нормальн|қалыпты"):
        return None
    n = q(t, r"моль")
    return [n[0] * Fraction(224, 10)] if len(n) == 1 and len(nums(t)) == 1 else None


# ---------------------------------------------------------------- информатика

_BASE = [(r"двоичн|екілік", 2), (r"восьмеричн|сегіздік", 8), (r"шестнадцатеричн|он алтылық", 16), (r"десятичн|ондық", 10)]


def base_basic(t, low):
    if not has(low, r"систем|санау жүйесі|в двоичн|в десятичн|в восьмеричн|в шестнадцатеричн|жүйесіне"):
        return None
    sub = re.search(r"\b([0-9A-F]+)([₀-₉]+)", t)
    targets = [b for rx, b in _BASE if re.search(r"(?:в|во)\s+(?:" + rx + r")|(?:" + rx + r")\w*\s+(?:санау\s+)?жүйесіне", low)]
    if len(targets) != 1:
        return None
    dst = targets[0]
    if sub:
        src, num = int(sub.group(2).translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))), sub.group(1)
    else:
        ns = re.findall(r"\b(\d+)\b", t)
        if len(ns) != 1:
            return None
        src, num = 10, ns[0]
    if src == dst:
        return None
    v = int(num, src)
    return [Fraction(v)] if dst == 10 else ["S:" + (format(v, "b") if dst == 2 else format(v, "o") if dst == 8 else format(v, "X"))]


RULES = [pythagoras_leg, percent_of, gcd_lcm, mean, shapes, derivative_y, physics_basic, chem_basic,
         chem_volume_named, base_basic, bare_formula]


def solve_basic(task: str):
    low = task.lower()
    for rule in RULES:
        try:
            r = rule(task, low)
        except Exception:   # noqa: BLE001
            r = None
        if r:
            return r
    return None
