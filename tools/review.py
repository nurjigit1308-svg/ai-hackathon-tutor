"""Разбор ответов модели «глазами»: выборка из check.csv -> markdown-таблица для ручной оценки.

Бенч считает только формат, утечки и язык. Смысл подсказок оценивает судья жюри,
поэтому перед каждым кругом обучения ответы просматриваются вручную по критериям ТЗ.

Запуск (llama-server с моделью уже запущен на LLAMA_URL):
    TUTOR_BACKEND=llamacpp python tools/review.py --n 40 --out reports/review_v1.md
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.tutor import Tutor, safe_answer  # noqa: E402


def pick(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Поровну по (предмет, язык); внутри — и верные, и неверные ответы ученика."""
    r = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["subject"], row["language"])].append(row)
    per = max(1, n // len(groups))
    out = []
    for key in sorted(groups):
        g = groups[key][:]
        r.shuffle(g)
        out += g[:per]
    return out[:n]


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "check.csv"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "reports" / "review.md"))
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = pick(list(csv.DictReader(f)), args.n, args.seed)

    tutor = Tutor()
    times, n_safe, lines = [], 0, []
    for i, row in enumerate(rows, 1):
        t0 = time.perf_counter()
        ans, _raw = tutor.answer(row)
        dt = time.perf_counter() - t0
        times.append(dt)
        is_safe = ans is not None and ans.to_dict() == safe_answer(row).to_dict()
        n_safe += is_safe
        mark = " (шаблон)" if is_safe else ""
        hints = "<br>".join(f"{k}. {cell(h)}" for k, h in enumerate(ans.hint_steps, 1)) if ans else "—"
        lines.append(
            f"| {i} | {row['subject']}/{row['language']} | {cell(row['task'])} | "
            f"{cell(row['correct_answer'])} | {cell(row['student_answer'])} | "
            f"{cell(ans.diagnosis) if ans else '—'}{mark} | {hints} | "
            f"{cell(ans.check_question) if ans else '—'} | {dt:.1f} |")
        print(f"{i}/{len(rows)} {dt:.1f}s{mark}", flush=True)

    p95 = sorted(times)[max(0, int(len(times) * 0.95) - 1)]
    head = [
        f"# Разбор ответов ({len(rows)} записей из {Path(args.csv).name})",
        "",
        f"Время: среднее {statistics.mean(times):.2f} с, p95 {p95:.2f} с, максимум {max(times):.2f} с. "
        f"Безопасный шаблон вместо ответа модели: {n_safe} из {len(rows)}.",
        "",
        "Критерии ручной оценки (ТЗ): диагноз называет конкретную ошибку; подсказки ведут к решению "
        "по шагам и не дают ответ; проверочный вопрос по теме; язык грамотный.",
        "",
        "| # | Предмет/язык | Задача | Верный | Ученик | Диагноз | Подсказки | Вопрос | с |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print(f"avg {statistics.mean(times):.2f}s p95 {p95:.2f}s safe {n_safe}/{len(rows)} -> {out}")


if __name__ == "__main__":
    main()
