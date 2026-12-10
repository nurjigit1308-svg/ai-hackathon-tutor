"""Скорость так, как её считает жюри (ТЗ): токены ответа (токенизатор Qwen3.5) / время ответа,
медиана по записям. Плюс среднее время и доля ответов, где сработал повтор или шаблон.

Запуск (llama-server с моделью на LLAMA_URL):
    TUTOR_BACKEND=llamacpp python tools/speed.py --n 40
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.tutor import Tutor, safe_answer  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from review import pick  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "check.csv"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081")
    with open(args.csv, encoding="utf-8") as f:
        rows = pick(list(csv.DictReader(f)), args.n, seed=2)

    tutor = Tutor()
    tps, times, n_safe = [], [], 0
    for row in rows:
        t0 = time.perf_counter()
        ans, _ = tutor.answer(row)
        dt = time.perf_counter() - t0
        text = json.dumps(ans.to_dict(), ensure_ascii=False)
        ntok = len(requests.post(url + "/tokenize", json={"content": text}, timeout=10).json()["tokens"])
        tps.append(ntok / dt)
        times.append(dt)
        n_safe += ans.to_dict() == safe_answer(row).to_dict()
    print(f"{args.label}: median {statistics.median(tps):.1f} tok/s, avg time {statistics.mean(times):.2f} s, "
          f"max {max(times):.2f} s, safe {n_safe}/{len(rows)}")


if __name__ == "__main__":
    main()
