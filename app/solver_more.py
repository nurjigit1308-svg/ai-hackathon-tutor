"""Химия и информатика: расчёты обычным кодом. Только для демо. Не узнали задачу — None."""

from __future__ import annotations

import math
import re
from fractions import Fraction

N = r"(-?\d+(?:[.,]\d+)?)"
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
AR = {"H": 1, "He": 4, "Li": 7, "Be": 9, "B": 11, "C": 12, "N": 14, "O": 16, "F": 19, "Ne": 20, "Na": 23,
      "Mg": 24, "Al": 27, "Si": 28, "P": 31, "S": 32, "Cl": 35.5, "Ar": 40, "K": 39, "Ca": 40, "Cr": 52,
      "Mn": 55, "Fe": 56, "Co": 59, "Ni": 59, "Cu": 64, "Zn": 65, "Br": 80, "Ag": 108, "Sn": 119, "I": 127,
      "Ba": 137, "Pb": 207, "Hg": 201, "Au": 197}
Z = {"H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10, "Na": 11, "Mg": 12,
     "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Fe": 26, "Cu": 29, "Zn": 30,
     "Br": 35, "Ag": 47, "I": 53, "Ba": 56, "Mn": 25, "Cr": 24, "Ni": 28, "Co": 27}


def f(s):
    return float(str(s).replace(",", ".").replace("−", "-"))


def has(low, *ws):
    return any(re.search(w, low) for w in ws)


# ---------------------------------------------------------------- химия

_FORMULA = r"(?<![A-Za-z])((?:[A-Z][a-z]?[₀-₉\d]*|\((?:[A-Z][a-z]?[₀-₉\d]*)+\)[₀-₉\d]*)+)"


def molar(formula: str) -> float | None:
    s = formula.translate(_SUB)

    def parse(i):
        total = 0.0
        while i < len(s):
            if s[i] == "(":
                v, i = parse(i + 1)
            elif s[i] == ")":
                i += 1
                m = re.match(r"\d+", s[i:])
                return total, i
            else:
                m = re.match(r"([A-Z][a-z]?)", s[i:])
                if not m or m.group(1) not in AR:
                    raise ValueError(s)
                v, i = AR[m.group(1)], i + len(m.group(1))
            m = re.match(r"\d+", s[i:])
            k = int(m.group(0)) if m else 1
            i += len(m.group(0)) if m else 0
            total += v * k
        return total, i

    # скобки: множитель после «)» применяем к содержимому
    def parse2(i):
        total = 0.0
        while i < len(s):
            if s[i] == "(":
                v, i = parse2(i + 1)
            elif s[i] == ")":
                return total, i + 1
            else:
                m = re.match(r"([A-Z][a-z]?)", s[i:])
                if not m or m.group(1) not in AR:
                    raise ValueError(s)
                v, i = AR[m.group(1)], i + len(m.group(1))
            m = re.match(r"\d+", s[i:])
            k = int(m.group(0)) if m else 1
            i += len(m.group(0)) if m else 0
            total += v * k
        return total, i
    try:
        return parse2(0)[0]
    except (ValueError, IndexError):
        return None


def atoms(formula: str) -> dict:
    """Число атомов каждого элемента с учётом скобок: Ca(NO₃)₂ → {Ca: 1, N: 2, O: 6}."""
    s = formula.translate(_SUB)

    def parse(i):
        out = {}
        while i < len(s):
            if s[i] == "(":
                sub, i = parse(i + 1)
            elif s[i] == ")":
                return out, i + 1
            else:
                m = re.match(r"[A-Z][a-z]?", s[i:])
                sub, i = {m.group(0): 1}, i + len(m.group(0))
            m = re.match(r"\d+", s[i:])
            k = int(m.group(0)) if m else 1
            i += len(m.group(0)) if m else 0
            for e, c in sub.items():
                out[e] = out.get(e, 0) + c * k
        return out, i
    return parse(0)[0]


def formulas(task):
    return [x for x in re.findall(_FORMULA, task) if re.search(r"[A-Z]", x) and molar(x)]


def molar_mass(task, low):
    if not has(low, r"молярн\w* масс|молярлық массас") or has(low, r"раствор|ерітінді|концентрац|г\b"):
        return None
    fs = formulas(task)
    return [molar(fs[0])] if len(fs) == 1 else None


def rel_density(task, low):
    if not has(low, r"относительн\w* плотност|салыстырмалы тығыздығ"):
        return None
    fs = [x for x in formulas(task) if x not in ("H", "H₂")]
    if len(fs) != 1:
        return None
    if has(low, r"по водороду|сутек бойынша"):
        return [molar(fs[0]) / 2]
    if has(low, r"по воздуху|ауа бойынша"):
        return [molar(fs[0]) / 29]
    return None


def element_fraction(task, low):
    if not has(low, r"массов\w* дол\w* элемент|элементтің массалық үлес"):
        return None
    m = re.search(r"(?:элемента|элементтің)\s+([A-Z][a-z]?)\b", task)
    fs = [x for x in formulas(task) if len(x) > 2 or re.search(r"\d|[₀-₉]", x)]
    if not m or len(fs) != 1:
        return None
    el = m.group(1)
    cnt = atoms(fs[0]).get(el, 0)
    mm = re.search(r"M\s*=\s*" + N, task)
    M = f(mm.group(1)) if mm else molar(fs[0])
    return [AR[el] * cnt / M * 100] if el in AR and cnt else None


def solution_fraction(task, low):
    if not has(low, r"массов\w* дол|массалық үлес") or has(low, r"смешал|араластыр|элемент"):
        return None
    w = re.search(N + r"\s*г\s+(?:воды|су)", task)
    s = re.findall(N + r"\s*г\s+(?:[A-Z]|[А-Яа-я]*\s*[A-Z])", task)
    ss = [x for x in re.findall(N + r"\s*г\b", task)]
    if not w or len(ss) != 2:
        return None
    water = f(w.group(1))
    solute = [f(x) for x in ss if f(x) != water]
    return [solute[0] / (solute[0] + water) * 100] if len(solute) == 1 else None


def molarity(task, low):
    if not has(low, r"молярн\w* концентрац|молярлық концентрац"):
        return None
    v = re.findall(N + r"\s*мл", task)
    m = re.findall(N + r"\s*г\b", task)
    fs = formulas(task)
    if len(v) == 1 and len(m) == 1 and len(fs) == 1:
        return [f(m[0]) / molar(fs[0]) / (f(v[0]) / 1000)]
    return None


def particles(task, low):
    if not has(low, r"сколько молекул|неше молекула|формульных единиц|число частиц"):
        return None
    m = re.findall(N + r"\s*г\b", task)
    fs = [x for x in formulas(task) if x not in ("N",)]
    if len(m) == 1 and len(fs) == 1:
        return [f(m[0]) / molar(fs[0]) * 6.02]
    return None


def ph(task, low):
    if not re.search(r"\bpH\b", task):
        return None
    c = re.search(r"(?:концентрац\w*|концентрациясы)\s*(?:HCl|NaOH|KOH|HNO₃|[A-Z][A-Za-z₀-₉()]*)?\s*(?:в растворе\s*)?" + N, task)
    if not c:
        return None
    cv = f(c.group(1))
    dil = re.search(r"в\s+(\d+)\s+раз|(\d+)\s+есе", task)
    if dil and has(low, r"разбавил|сұйылт"):
        cv /= f(dil.group(1) or dil.group(2))
    ka = re.search(r"K[ₐa]\s*=\s*" + N + r"\s*·\s*10([⁻\-−]?[⁰¹²³⁴⁵⁶⁷⁸⁹\d]+)", task)
    if ka:
        e = int(ka.group(2).replace("⁻", "-").replace("−", "-").translate(_SUP))
        return [-math.log10(math.sqrt(f(ka.group(1)) * 10 ** e * cv))]
    if re.search(r"NaOH|KOH|LiOH", task):
        return [14 + math.log10(cv)]
    if re.search(r"\bHCl\b|HNO₃|HBr|HI\b", task):
        return [-math.log10(cv)]
    return None


def ion_electrons(task, low):
    m = re.search(r"(?:ион|ионы|ионында)\s+([A-Z][a-z]?)([⁰¹²³⁴⁵⁶⁷⁸⁹]*)([⁺⁻])", task)
    if not m or not has(low, r"электрон"):
        return None
    if m.group(1) not in Z:
        return None
    ch = int(m.group(2).translate(_SUP) or 1)
    return [Z[m.group(1)] - ch if m.group(3) == "⁺" else Z[m.group(1)] + ch]


def vant_hoff(task, low):
    if not has(low, r"γ|вант|температурн\w* коэффициент"):
        return None
    g = re.search(r"γ\s*=\s*" + N, task)
    t = re.findall(N + r"\s*°", task)
    if g and len(t) == 2:
        ratio = f(g.group(1)) ** ((f(t[1]) - f(t[0])) / 10)
        tm = re.findall(N + r"\s*мин", task)
        if has(low, r"за сколько минут|неше минутта|қанша минутта"):
            return [f(tm[0]) / ratio] if len(tm) == 1 else None
        return [ratio] if has(low, r"во сколько раз|неше есе") else None
    return None


def dilution(task, low):
    if not has(low, r"воды нужно добавить|су қосу"):
        return None
    v = re.findall(N + r"\s*мл", task)
    c = re.findall(N + r"\s*моль/л", task)
    if len(v) == 1 and len(c) == 2:
        return [f(v[0]) * f(c[0]) / f(c[1]) - f(v[0])]
    return None


def mixing(task, low):
    if not has(low, r"смешали|араластырды"):
        return None
    m = re.findall(N + r"\s*г\s+" + N + r"\s*%", task)
    if len(m) == 2:
        a, b = [(f(x), f(p)) for x, p in m]
        return [(a[0] * a[1] + b[0] * b[1]) / (a[0] + b[0])]
    return None


def isotopes(task, low):
    if not has(low, r"изотоп"):
        return None
    m = re.findall(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)[A-Z][a-z]?\s*\(\s*" + N + r"\s*%\s*\)", task)
    if len(m) == 2:
        return [sum(int(a.translate(_SUP)) * f(p) for a, p in m) / 100]
    return None


def gas_volume(task, low):
    if not has(low, r"объ[её]м|көлем") or not has(low, r"кпа"):
        return None
    n = re.findall(N + r"\s*моль(?!/)", task)
    t = re.findall(N + r"\s*°", task)
    p = re.findall(N + r"\s*кПа", task)
    if len(n) == 1 and len(t) == 1 and len(p) == 1:
        return [f(n[0]) * 8.31 * (f(t[0]) + 273) / f(p[0])]
    return None


def kinetics(task, low):
    if not has(low, r"первого порядка|бірінші ретті"):
        return None
    k = re.search(N + r"\s*мин⁻¹", task)
    c = re.findall(N + r"\s*моль/л", task)
    t = re.findall(N + r"\s*мин(?!⁻)", task)
    if k and len(c) == 1 and len(t) == 1:
        return [f(c[0]) * math.exp(-f(k.group(1)) * f(t[0]))]
    return None


# ---------------------------------------------------------------- информатика

BASES = {"двоичн": 2, "екілік": 2, "восьмеричн": 8, "сегіздік": 8, "десятичн": 10, "ондық": 10,
         "шестнадцатеричн": 16, "он алтылық": 16}


def base_convert(task, low):
    if not has(low, r"переведите|аударыңыз|келтіріңіз"):
        return None
    m = re.search(r"\b([0-9A-F]+)([₀-₉]+)", task)
    found = [(low.find(k), b) for k, b in BASES.items() if k in low]
    found.sort()
    if m:
        src, num = int(m.group(2).translate(_SUB)), m.group(1)
        dst = [b for _, b in found if b != src]
    else:
        nm = re.search(r"(?:число|санды|сан)\s+(\d+)|\b(\d{2,})\b", task)
        if not nm or len(found) < 2:
            return None
        num, src, dst = nm.group(1) or nm.group(2), found[0][1], [found[1][1]]
    if not dst:
        return None
    try:
        v = int(num, src)
    except ValueError:
        return None
    d = dst[0]
    return [Fraction(v)] if d == 10 else ["S:" + (format(v, "b") if d == 2 else format(v, "o") if d == 8 else format(v, "X"))]


def bin_add(task, low):
    if not has(low, r"сложите двоичн|екілік сандарды қос"):
        return None
    m = re.findall(r"\b([01]+)₂", task)
    return ["S:" + format(int(m[0], 2) + int(m[1], 2), "b")] if len(m) == 2 else None


def count_ones(task, low):
    if not has(low, r"сколько единиц|неше бірлік"):
        return None
    m = re.findall(r"\b(\d+)\b", task)
    return [Fraction(bin(int(m[0])).count("1"))] if len(m) == 1 else None


UNIT_BITS = {"бит": 1, "байт": 8, "кбит": 1024, "кбайт": 8 * 1024, "мбайт": 8 * 1024 * 1024, "мбит": 1024 * 1024}


def info_units(task, low):
    m = re.search(r"сколько\s+(бит|байт|кбайт|кбит|мбайт)\w*\s+(?:содержится\s+)?в\s+" + N + r"\s*(бит|байт|кбайт|кбит|мбайт)", low)
    if not m:
        return None
    return [f(m.group(2)) * UNIT_BITS[m.group(3)] / UNIT_BITS[m.group(1)]]


def _out_unit(low):
    for u in ("кбайт", "мбайт", "байт", "бит"):
        if re.search(r"(?:в|в\s+единицах)\s+" + u + r"|" + u + r"\w*\s*(?:-?пен|-?мен|\?)|неше\s+" + u, low):
            return UNIT_BITS[u]
    return None


def image_volume(task, low):
    if not has(low, r"растров|растрлық"):
        return None
    wh = re.search(r"(\d+)\s*[×x]\s*(\d+)", task)
    col = re.search(r"(\d+)\s*(?:цвет|түс)", low)
    u = _out_unit(low)
    if wh and col and u:
        bits = int(wh.group(1)) * int(wh.group(2)) * math.ceil(math.log2(int(col.group(1))))
        return [Fraction(bits, int(u))]
    return None


def sound_volume(task, low):
    if not has(low, r"звук|дыбыс"):
        return None
    hz = re.search(N + r"\s*кгц", low)
    b = re.search(N + r"\s*бит", low)
    t = re.search(N + r"\s*(?:с\b|сек)", low)
    u = _out_unit(low)
    ch = 2 if has(low, r"стерео") else 1 if has(low, r"моно") else None
    if hz and b and t and u and ch:
        return [f(hz.group(1)) * 1000 * f(b.group(1)) * f(t.group(1)) * ch / u]
    return None


def transfer_time(task, low):
    if not has(low, r"передаётся|передается|жіберіледі|беріледі") or not has(low, r"секунд|уақыт"):
        return None
    s = re.search(N + r"\s*(кбайт|мбайт|байт)", low)
    v = re.search(N + r"\s*бит/с", low)
    if s and v:
        return [f(s.group(1)) * UNIT_BITS[s.group(2)] / f(v.group(1))]
    return None


def message_volume(task, low):
    if not has(low, r"алфавит"):
        return None
    a = re.search(r"(\d+)\s*(?:символ|таңба)", low)
    n = re.findall(r"(\d+)\s*(?:символ|таңба)", low)
    u = _out_unit(low)
    if len(n) == 2 and u:
        alph, length = int(n[0]), int(n[1])
        return [Fraction(math.ceil(Fraction(math.ceil(math.log2(alph)) * length, int(u))))]
    return None


def signals(task, low):
    if not has(low, r"сигнал") or not has(low, r"лампоч|шам"):
        return None
    k = re.search(r"(\d+)\s*(?:лампоч|шам)", low)
    c = re.search(r"(\d+)\s*(?:цвет|түс)", low)
    return [Fraction(int(c.group(1)) ** int(k.group(1)))] if k and c else None


def subnet(task, low):
    m = re.search(r"\d+\.\d+\.\d+\.\d+/(\d+)", task)
    if not m or not has(low, r"узл|түйін"):
        return None
    return [Fraction(2 ** (32 - int(m.group(1))) - 2)]


def euclid(task, low):
    if not has(low, r"наибольш\w* общ\w* делител|ең үлкен ортақ бөлгіш|евклид"):
        return None
    ns = [int(x) for x in re.findall(r"\b(\d+)\b", task)]
    return [Fraction(math.gcd(ns[0], ns[1]))] if len(ns) == 2 else None


def binsearch(task, low):
    if not has(low, r"двоичн\w* поиск|екілік із"):
        return None
    ns = [int(x) for x in re.findall(r"\b(\d+)\b", task)]
    return [Fraction(int(math.floor(math.log2(ns[0]))) + 1)] if len(ns) == 1 else None


def twos(task, low):
    if not has(low, r"дополнительн\w* код|қосымша код"):
        return None
    m = re.search(r"([−-]\d+)", task)
    b = re.search(r"(\d+)-?\s*(?:бит|разряд)", low)
    if m and b:
        v, w = int(m.group(1).replace("−", "-")), int(b.group(1))
        return ["S:" + format(v & (2 ** w - 1), "0" + str(w) + "b")]
    return None


def bubble(task, low):
    if not has(low, r"пузырьк|көпіршік"):
        return None
    m = re.search(r"\[([\d,\s−-]+)\]", task)
    if not m:
        return None
    a = [int(x.replace("−", "-")) for x in m.group(1).split(",")]
    inv = sum(1 for i in range(len(a)) for j in range(i + 1, len(a)) if a[i] > a[j])
    return [Fraction(inv)]


def stack(task, low):
    if not has(low, r"стек"):
        return None
    ops = re.findall(r"(push\s+-?\d+|pop)", task)
    if not ops:
        return None
    st = []
    for o in ops:
        if o == "pop":
            if not st:
                return None
            st.pop()
        else:
            st.append(int(o.split()[1]))
    return [Fraction(st[-1])] if st and has(low, r"вершин|төбес|жоғар") else None


def recurrence(task, low):
    m = re.search(r"F\((\d+)\)\s*=\s*(-?\d+)\s*;\s*F\(n\)\s*=\s*([^.]+?)\s+(?:при|егер|n\s*>)", task)
    tgt = re.search(r"(?:Найдите|табыңыз)?\s*F\((\d+)\)\s*(?:\.|мәнін|$)", task[m.end():] if m else "")
    if not m or not tgt:
        return None
    body = m.group(3).replace("−", "-").replace("·", "*").replace("F(n - 1)", "p").replace("F(n-1)", "p")
    if re.search(r"[^\dnp+\-*/() ]", body):
        return None
    k0, v = int(m.group(1)), int(m.group(2))
    for n in range(k0 + 1, int(tgt.group(1)) + 1):
        v = eval(body, {"__builtins__": {}}, {"n": n, "p": v})   # только цифры, n, p и + - * / ( )
    return [Fraction(v)]


def truth_count(task, low):
    if not has(low, r"истин|ақиқат"):
        return None
    m = re.search(r"([()A-Z¬∧∨→↔\s]+[∧∨→↔][()A-Z¬∧∨→↔\s]+)", task)
    if not m:
        return None
    e = m.group(1).strip()
    vars_ = sorted(set(re.findall(r"\b([A-Z])\b", e)))
    if not vars_ or len(vars_) > 5:
        return None
    py = e
    for _ in range(10):   # A → B  ==  (not A) or B
        if "→" not in py:
            break
        new = re.sub(r"(¬?\([^()]*\)|¬?[A-Z])\s*→\s*(¬?\([^()]*\)|¬?[A-Z])", r"(¬\1 ∨ \2)", py, count=1)
        if new == py:
            return None
        py = new
    if "→" in py:
        return None
    py = py.replace("¬", " not ").replace("∧", " and ").replace("∨", " or ").replace("↔", " == ")
    if re.search(r"[^A-Z()notandr=\s]", py):
        return None
    cnt = 0
    for i in range(2 ** len(vars_)):
        env = {v: bool(i >> k & 1) for k, v in enumerate(vars_)}
        cnt += bool(eval(py, {"__builtins__": {}}, env))   # только переменные A-Z и not/and/or/==
    return [Fraction(cnt)]


RULES = [molar_mass, rel_density, element_fraction, solution_fraction, molarity, particles, ph, ion_electrons,
         vant_hoff, dilution, mixing, isotopes, gas_volume, kinetics,
         base_convert, bin_add, count_ones, info_units, image_volume, sound_volume, transfer_time,
         message_volume, signals, subnet, euclid, binsearch, twos, bubble, stack, recurrence, truth_count]


def solve_more(task: str):
    low = task.lower()
    for rule in RULES:
        try:
            r = rule(task, low)
        except Exception:   # noqa: BLE001
            r = None
        if r:
            return r
    return None
