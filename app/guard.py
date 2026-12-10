"""Строгая защита от утечки ответа и проверка языка — строже, чем app/leak.py.

Официальная проверка ищет утечки «в усиленном виде», поэтому здесь мы ловим больше:
  * само число верного ответа (как в leak.py), в том числе в другой записи: 2,13 / 2.13;
  * приближения нецелого ответа (в пределах 2 %): «примерно 2,1» при ответе 2,13;
  * для составного ответа — интервал, список корней, координаты — любое его число,
    которого нет ни в условии, ни в ответе ученика;
  * текстовый ответ целиком (как в leak.py).
"""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

from app.leak import _as_number, _numbers_in, is_same_answer, leaks_answer, normalize

KAZAKH_LETTERS = set("әғқңөұүһі")


def looks_kazakh(text: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text.lower())


# Иероглифы, кана, хангыль, арабица и т. п.: маленькая модель иногда «срывается» в них.
# Латиница и греческий допустимы — это формулы (pH, Kₐ, α, π).
_FOREIGN = re.compile(r"[֐-ࣿ฀-࿿぀-ヿ㐀-鿿가-힯豈-﫿＀-￯]")


def foreign_script(text: str) -> bool:
    return bool(_FOREIGN.search(text))


def language_ok(text: str, language: str) -> bool:
    return looks_kazakh(text) == (language == "kk") and not foreign_script(text)


# ---------------------------------------------------------------- качество текста
# На незнакомых темах маленькая модель пишет по-казахски «словами-призраками»
# (ашуытып, жылуқ, iterан) и вставляет английские слова (mass-ты, needed, area).
# Такой ответ лучше перегенерировать или заменить грамотным безопасным.

KK_WORD = re.compile(r"[a-zа-яёәғқңөұүһі]+", re.I)
# английское слово: только строчные, от 4 букв, не часть формулы (pV = nRT, mgh, sqrt(x), e^x)
_LATIN_WORD = re.compile(r"(?<![\w\\=+*/^·(_.])[a-z]{4,}(?![\w(=+*/^·²³⁻_.])")
_MIXED = re.compile(r"\b(?=\w*[a-z])(?=\w*[а-яёәғқңөұүһі])[a-zа-яёәғқңөұүһі]+\b", re.I)
_VOCAB_PATH = Path(__file__).with_name("kk_vocab.txt")
_kk_vocab: set[str] | None = None
KK_UNKNOWN_MAX = 0.10   # доля незнакомых словоформ (по замеру: знакомые темы — медиана 0 %, новые — 12 %)


def _vocab() -> set[str]:
    global _kk_vocab
    if _kk_vocab is None:
        _kk_vocab = set(_VOCAB_PATH.read_text(encoding="utf-8").split()) if _VOCAB_PATH.exists() else set()
    return _kk_vocab


def stray_latin(text: str, task: str) -> bool:
    """Английское слово или слово «латиница+кириллица», которых нет в условии (pH, sin, print — есть)."""
    task_words = {w.lower() for w in KK_WORD.findall(task)}
    if any(w.lower() not in task_words for w in _MIXED.findall(text)):
        return True
    allowed = task_words | {"sin", "cos", "tg", "ctg", "lim", "log", "ln", "max", "min", "mod", "div",
                            "and", "or", "not", "xor", "true", "false", "python", "print", "range",
                            "len", "if", "else", "elif", "for", "while", "def", "return", "int", "str", "list",
                            "sqrt", "floor", "ceil", "none", "null", "break", "append", "input", "bool", "float"}
    return any(w.lower() not in allowed for w in _LATIN_WORD.findall(text))


def kk_unknown_share(text: str, task: str) -> float:
    vocab = _vocab()
    if not vocab:
        return 0.0
    task_words = {w.lower() for w in KK_WORD.findall(task)}
    words = [w.lower() for w in KK_WORD.findall(text) if len(w) >= 3 and not w.isascii()]
    unknown = [w for w in words if w not in vocab and w not in task_words]
    return len(unknown) / max(1, len(words))


def text_ok(text: str, task: str, language: str) -> bool:
    if stray_latin(text, task):
        return False
    return language != "kk" or kk_unknown_share(text, task) <= KK_UNKNOWN_MAX


def _close(a: Fraction, b: Fraction, rel: Fraction) -> bool:
    if b == 0:
        return a == 0
    return abs(a - b) / abs(b) <= rel


def strict_leak(text: str, correct: str, task: str, student: str = "") -> bool:
    if not text.strip():
        return False
    if leaks_answer(text, correct, task):
        return True
    out_nums = _numbers_in(text)
    task_nums = set(_numbers_in(task))
    single = _as_number(correct)
    if single is not None:
        if single in task_nums:
            return False
        if single.denominator != 1 and abs(single) >= Fraction(1, 100):
            return any(_close(v, single, Fraction(1, 50)) for v in out_nums
                       if v not in task_nums)
        return False
    # составной ответ: «(−4; 28)», «4; 9», «x = 3, y = 2»
    parts = [v for v in _numbers_in(correct)]
    student_nums = set(_numbers_in(student))
    risky = [v for v in parts if v not in task_nums and v not in student_nums
             and not (v.denominator == 1 and abs(v) <= 1)]
    return any(v in risky for v in out_nums)


_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def scrub(text: str, correct: str, task: str, student: str = "") -> str:
    """Удаляет из текста предложения, в которых есть утечка."""
    sents = [s for s in _SENT_SPLIT.split(text.strip()) if s]
    kept = [s for s in sents if not strict_leak(s, correct, task, student)]
    return " ".join(kept).strip()


__all__ = ["looks_kazakh", "language_ok", "text_ok", "strict_leak", "scrub", "is_same_answer", "normalize"]
