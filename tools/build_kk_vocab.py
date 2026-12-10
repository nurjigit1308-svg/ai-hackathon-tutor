"""Словарь казахских словоформ для проверки качества ответа (app/guard.py: kk_text_ok).

Берём слова из открытых данных организаторов (train.csv, check.csv) и наших
синтетических данных, а также из безопасных шаблонов. Пишем app/kk_vocab.txt.
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.guard import KK_WORD  # noqa: E402
from app.tutor import SAFE  # noqa: E402


def main():
    words = set()
    files = [ROOT / "data/train.csv", ROOT / "data/check.csv", *sorted((ROOT / "data/synthetic").glob("*.csv"))]
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["language"] == "kk":
                for k in ("task", "ref_diagnosis", "ref_hints", "ref_check"):
                    words.update(w.lower() for w in KK_WORD.findall(r.get(k) or ""))
    for v in SAFE["kk"].values():
        for s in ([v] if isinstance(v, str) else v):
            words.update(w.lower() for w in KK_WORD.findall(s))
    words = sorted(w for w in words if len(w) >= 3 and re.search(r"[а-яёәғқңөұүһі]", w))
    (ROOT / "app/kk_vocab.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    print(len(words), "word forms")


if __name__ == "__main__":
    main()
