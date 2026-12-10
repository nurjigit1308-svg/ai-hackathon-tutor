"""Физика: величины находим по единицам измерения, тип задачи — по ключевым словам. Только для демо.

Ответ переводим в единицы, которые просит условие («в кДж», «в см», «в мкФ»).
Не узнали задачу — None.
"""

from __future__ import annotations

import math
import re

N = r"(-?\d+(?:[.,]\d+)?)"


def f(s: str) -> float:
    return float(s.replace(",", ".").replace("−", "-"))


def q(task: str, unit: str, scale: float = 1.0):
    """Все значения с данной единицей (единица — регулярное выражение)."""
    return [f(m) * scale for m in re.findall(N + r"\s*(?:" + unit + r")(?![A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі²³])", task.replace("−", "-"))]


def one(task, unit, scale=1.0):
    v = q(task, unit, scale)
    return v[0] if len(v) == 1 else None


def g_of(task):
    m = re.search(r"g\s*=\s*" + N, task)
    return f(m.group(1)) if m else 9.8


def want(task, units: dict, default: float = 1.0) -> float:
    """Делитель для ответа: «в кДж» → 1000."""
    for u, k in units.items():
        if re.search(r"(?:в|в\s+единицах)\s+" + u + r"\b|" + u + r"\s*-?\s*(?:пен|мен|бен|пен)\b", task):
            return k
    return default


def time_s(task):
    v = q(task, r"с|сек") + q(task, r"мин", 60) + q(task, r"ч|час|сағ", 3600)
    return v[0] if len(v) == 1 else None


def speed(task):
    v = q(task, r"м/с") + q(task, r"км/ч|км/сағ", 1 / 3.6)
    return v


def has(low, *ws):
    return any(re.search(w, low) for w in ws)


# ---------------------------------------------------------------- правила

def ohm_full(task, low):
    if not has(low, r"эдс|эқк"):
        return None
    e = one(task, "В")
    rs = q(task, "Ом")
    if e is None or len(rs) != 2:
        return None
    return [e / (rs[0] + rs[1])]


def ohm(task, low):
    if has(low, r"эдс|эқк|параллел|последоват|тізбектей|параллель"):
        return None
    u, r, i = q(task, "В"), q(task, "Ом") + q(task, "кОм", 1000), q(task, "А")
    if has(low, r"сил\w* тока|ток күш") and len(u) == 1 and len(r) == 1 and not i:
        return [u[0] / r[0]]
    if has(low, r"напряжени|кернеу") and len(i) == 1 and len(r) == 1 and not u:
        return [i[0] * r[0]]
    if has(low, r"сопротивлени|кедергі") and len(u) == 1 and len(i) == 1 and not r:
        return [u[0] / i[0]]
    return None


def joule_lenz(task, low):
    if not has(low, r"теплот|жылу") or has(low, r"нагре|қыздыр|°"):
        return None
    i, r, t = q(task, "А"), q(task, "Ом"), time_s(task)
    if len(i) == 1 and len(r) == 1 and t:
        return [i[0] ** 2 * r[0] * t / want(task, {"кДж": 1000, "МДж": 1e6})]
    return None


def mixed_resistors(task, low):
    if not has(low, r"параллельно|параллель") or not has(low, r"последовательно|тізбектей"):
        return None
    m = re.search(N + r"\s*Ом\s*(?:и|және)\s*" + N + r"\s*Ом[^.]*?(?:параллел)", task)
    rs = q(task, "Ом")
    if not m or len(rs) != 3:
        return None
    a, b = f(m.group(1)), f(m.group(2))
    rest = [x for x in rs if x not in (a, b)] or [rs[2]]
    return [a * b / (a + b) + rest[0]]


def capacitors(task, low):
    if not has(low, r"конденсатор") or not has(low, r"ёмкость батареи|емкость батареи|батареяның сыйымдылығ|сыйымдылығын"):
        return None
    c = q(task, "мкФ")
    if len(c) != 2:
        return None
    if has(low, r"последовательно|тізбектей"):
        return [c[0] * c[1] / (c[0] + c[1])]
    if has(low, r"параллельно|параллель"):
        return [c[0] + c[1]]
    return None


def capacitor_discharge(task, low):
    if not has(low, r"разряжа|разрядк|разрядтал"):
        return None
    c, u = one(task, "мкФ", 1e-6), one(task, "В")
    r = (q(task, "кОм", 1000) + q(task, "Ом"))
    t = q(task, r"с")
    if c and u and len(r) == 1 and len(t) == 1:
        return [u * math.exp(-t[0] / (r[0] * c))]
    return None


def coulomb(task, low):
    if not has(low, r"заряд") or not has(low, r"сил|күш"):
        return None
    qs = q(task, "мкКл", 1e-6) + q(task, "нКл", 1e-9)
    r = q(task, "см", 0.01) + q(task, r"м")
    km = re.search(r"k\s*=\s*" + N + r"\s*·\s*10\^?(\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)", task)
    if len(qs) != 2 or len(r) != 1:
        return None
    return [9e9 * qs[0] * qs[1] / r[0] ** 2]


def newton_friction(task, low):
    if not has(low, r"трени|үйкеліс") or has(low, r"наклон|көлбеу"):
        return None
    m, F = one(task, "кг"), one(task, "Н")
    mu = re.search(r"(?:коэффициент трения|үйкеліс коэффициенті)\D{0,15}" + N, task, re.I)
    if m and F and mu and has(low, r"ускорени|үдеу"):
        return [(F - f(mu.group(1)) * m * g_of(task)) / m]
    return None


def incline(task, low):
    if not has(low, r"наклон|көлбеу") or not has(low, r"ускорени|үдеу"):
        return None
    a = one(task, "°")
    mu = re.search(r"(?:коэффициент трения|үйкеліс коэффициенті)\D{0,15}" + N, task, re.I)
    if a is None or not mu:
        return None
    r = math.radians(a)
    return [g_of(task) * (math.sin(r) - f(mu.group(1)) * math.cos(r))]


def projectile(task, low):
    if not has(low, r"под углом|бұрыш") or not has(low, r"дальност|қашықтығ"):
        return None
    v, a = speed(task), one(task, "°")
    if len(v) != 1 or a is None:
        return None
    return [v[0] ** 2 * math.sin(math.radians(2 * a)) / g_of(task)]


def wavelength(task, low):
    if not has(low, r"длин\w* волны|толқын ұзындығ"):
        return None
    fr = q(task, "Гц") + q(task, "кГц", 1e3) + q(task, "МГц", 1e6)
    v = speed(task)
    if len(fr) == 1 and len(v) == 1:
        return [v[0] / fr[0]]
    return None


def refraction(task, low):
    if not has(low, r"преломлени|сыну"):
        return None
    a = one(task, "°")
    n = re.search(r"(?:показатель преломления|сыну көрсеткіші)[^\d]{0,25}" + N, task, re.I)
    if a is None or not n:
        return None
    s = math.sin(math.radians(a)) / f(n.group(1))
    return [math.degrees(math.asin(s))] if abs(s) <= 1 else None


def decay(task, low):
    if not has(low, r"полураспад|жартылай ыдырау"):
        return None
    m = re.search(r"(?:из|ішінен|)\s*(\d+)\s*(?:ядер|ядро)", task)
    ts = re.findall(N + r"\s*(?:сут|ч|час|мин|лет|год|с\b|тәул|сағ|жыл)", task)
    nums = re.findall(r"\d+", task)
    if len(ts) != 2 or len(nums) != 3:
        return None
    n0 = [int(x) for x in nums if x not in [t.split(",")[0] for t in ts]]
    if len(n0) != 1:
        return None
    return [n0[0] * 2 ** (-f(ts[1]) / f(ts[0]))]


def power_lift(task, low):
    if not has(low, r"мощност|қуат") or not has(low, r"поднима|көтер"):
        return None
    m = one(task, "кг") or (one(task, "т", 1000))
    h, t = one(task, r"м"), time_s(task)
    if m and h and t:
        return [m * g_of(task) * h / t / want(task, {"кВт": 1000})]
    return None


def loop(task, low):
    if not has(low, r"мёртв\w* петл|мертв\w* петл|өлі тұзақ"):
        return None
    r = one(task, r"м")
    return [2.5 * r] if r else None


def inelastic(task, low):
    if not has(low, r"сцепля|неупруг|бірігіп|серпімсіз|ілініс"):
        return None
    ms, vs = q(task, "кг"), speed(task)
    if len(ms) == 2 and len(vs) == 1:
        return [ms[0] * vs[0] / (ms[0] + ms[1])]
    return None


def pendulum(task, low):
    if not has(low, r"период|тербеліс периоды|периодын"):
        return None
    if has(low, r"пружин|серіппе"):
        m, k = one(task, "кг"), one(task, r"Н/м")
        return [2 * math.pi * math.sqrt(m / k)] if m and k else None
    if has(low, r"маятник"):
        l = q(task, "см", 0.01) + q(task, r"м")
        return [2 * math.pi * math.sqrt(l[0] / g_of(task))] if len(l) == 1 else None
    return None


def uniform_accel(task, low):
    if not has(low, r"разгон|ускорени|үдеу") or not has(low, r"путь|жол"):
        return None
    v0, a, t = speed(task), q(task, r"м/с²|м/с2"), time_s(task)
    if len(v0) == 1 and len(a) == 1 and t:
        return [v0[0] * t + a[0] * t * t / 2]
    return None


def free_fall(task, low):
    if not has(low, r"свободно падает|еркін түс") or not has(low, r"врем|уақыт"):
        return None
    h = one(task, r"м")
    return [math.sqrt(2 * h / g_of(task))] if h else None


def archimedes(task, low):
    if not has(low, r"выталкивающ|архимед|ығыстырушы"):
        return None
    v = q(task, "см³", 1e-6) + q(task, "дм³", 1e-3) + q(task, "м³(?!\\))") + q(task, "л", 1e-3)
    rho = re.search(r"(?:плотность (?:воды|масла|керосина|машинного масла|жидкости|спирта)|(?:судың|майдың|керосиннің|спирттің|сұйықтықтың) тығыздығы)\D{0,10}" + N, task, re.I)
    v = [x for x in v]
    if not rho or not v:
        return None
    return [f(rho.group(1)) * g_of(task) * v[0]]


def mendeleev(task, low):
    if not has(low, r"давлени|қысым") or not has(low, r"моль"):
        return None
    v = q(task, "л", 1e-3) + q(task, "м³")
    n = one(task, "моль")
    t = q(task, "°C|°С", 1) or []
    tk = [x + 273 for x in t] + q(task, "К")
    if len(v) == 1 and n and len(tk) == 1:
        r = re.search(r"R\s*=\s*" + N, task)
        return [n * (f(r.group(1)) if r else 8.31) * tk[0] / v[0] / want(task, {"кПа": 1000, "МПа": 1e6})]
    return None


def heat_balance(task, low):
    if not has(low, r"смешали|араластырды") or not has(low, r"температур"):
        return None
    ms, ts = q(task, "кг"), q(task, "°C|°С")
    if len(ms) == 2 and len(ts) == 2:
        return [(ms[0] * ts[0] + ms[1] * ts[1]) / (ms[0] + ms[1])]
    return None


def carnot(task, low):
    if not has(low, r"кпд|пәк"):
        return None
    ts = q(task, "°C|°С")
    tk = [x + 273 for x in ts] + q(task, "К")
    if len(tk) == 2:
        hot, cold = max(tk), min(tk)
        return [(1 - cold / hot) * 100]
    return None


def lens(task, low):
    if not has(low, r"линз"):
        return None
    d = re.search(N + r"\s*см\s+от\s+(?:собирающей\s+)?линз", task) or re.search(r"линзадан\s+" + N, task)
    F = re.search(r"фокусн\w* расстояни\w*\s*" + N, task) or re.search(r"фокус аралығы\s*" + N, task)
    if not d or not F:
        return None
    dd, ff = f(d.group(1)), f(F.group(1))
    return [dd * ff / (dd - ff)] if dd != ff else None


def photo(task, low):
    if not has(low, r"фотоэлектрон|фотоэффект|работ\w* выхода|шығу жұмысы"):
        return None
    a = one(task, "эВ")
    lam = one(task, "нм")
    hc = re.search(r"hc\s*=\s*" + N, task)
    if a is not None and lam:
        return [(f(hc.group(1)) if hc else 1240) / lam - a]
    return None


def centripetal(task, low):
    if not has(low, r"центростремит|центрге тартқыш"):
        return None
    v, r = speed(task), q(task, r"м")
    if len(v) == 1 and len(r) == 1:
        return [v[0] ** 2 / r[0]]
    return None


RULES = [ohm_full, mixed_resistors, capacitors, capacitor_discharge, joule_lenz, ohm, coulomb, newton_friction,
         incline, projectile, wavelength, refraction, decay, power_lift, loop, inelastic, pendulum,
         uniform_accel, free_fall, archimedes, mendeleev, heat_balance, carnot, lens, photo, centripetal]


def solve_phys(task: str):
    low = task.lower()
    for rule in RULES:
        try:
            r = rule(task, low)
        except Exception:   # noqa: BLE001
            r = None
        if r:
            return r
    return None
