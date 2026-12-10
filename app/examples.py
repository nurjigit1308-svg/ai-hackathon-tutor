"""Поиск похожей задачи с проверенным разбором (только для демо, не для POST /tutor).

Модель объясняет точнее, когда перед задачей видит образец разбора той же темы.
Похожесть — обычный код (TF-IDF по словам условия и названию темы), не нейросеть.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

_PATH = Path(__file__).with_name("demo_examples.json")
_WORD = re.compile(r"[a-zа-яёәғқңөұүһі₀-₉]+|[A-Z][a-z]?\d*", re.I)
MIN_SCORE = 0.35   # ниже — образец скорее мешает, чем помогает
# Знаки, по которым видно тип задачи, даже если слов мало: «3/5 + 1/3», «log₂ 64», «x² − 5x»
_MARKS = [("#frac", r"\d+\s*/\s*\d+"), ("#pow", r"[²³]|\^\s*\d"), ("#log", r"\blog|\blg\b|\bln\b"),
          ("#trig", r"\b(sin|cos|tg|ctg)\b"), ("#int", r"∫"), ("#lim", r"\blim\b"), ("#pct", r"%"),
          ("#x", r"\bx\b"), ("#prog", r"\bfor\b|\bprint\b|\bif\b|range\(|len\(")]


def _tokens(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text):
        w = w.lower()
        if len(w) >= 3 and not w.isdigit():
            out.append(w[:6])   # грубая основа слова: «катеты» и «катетов» совпадут
    out += [m for m, rx in _MARKS if re.search(rx, text, re.I) for _ in range(3)]   # знаки весят больше слов
    return out


class ExampleIndex:
    def __init__(self, path: Path = _PATH):
        self.rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        docs = [Counter(_tokens(r["task"] + " " + r["topic"])) for r in self.rows]
        df = Counter(t for d in docs for t in d)
        n = max(1, len(docs))
        self.idf = {t: math.log(n / c) + 1 for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts: Counter) -> dict[str, float]:
        v = {t: c * self.idf.get(t, math.log(len(self.rows) + 1) + 1) for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def best(self, task: str, language: str, subject: str | None = None) -> tuple[dict | None, float]:
        q = self._vec(Counter(_tokens(task)))
        best, best_s = None, 0.0
        for r, v in zip(self.rows, self.vecs):
            if r["language"] != language:
                continue
            s = sum(w * v.get(t, 0.0) for t, w in q.items())
            if subject and r["subject"] == subject:
                s *= 1.15
            if s > best_s:
                best, best_s = r, s
        return (best, best_s) if best_s >= MIN_SCORE else (None, best_s)


_index: ExampleIndex | None = None


def index() -> ExampleIndex:
    global _index
    if _index is None:
        _index = ExampleIndex()
    return _index
