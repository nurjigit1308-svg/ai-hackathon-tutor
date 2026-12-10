"""База образцов для демо (app/examples.py): проверенные разборы по темам.

Источники: открытые данные организаторов (train.csv, check.csv), наша синтетика
(data/synthetic/*.csv) и разборы школьных тем (data/demo_school_refs.json).
По 2 записи с неверным ответом на каждую пару «тема + язык». Пишет app/demo_examples.json.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("subject", "language", "topic", "task", "correct_answer", "student_answer",
          "ref_diagnosis", "ref_hints", "ref_check")
PER_TOPIC = 2


def main():
    picked: dict[tuple, list] = {}
    files = [ROOT / "data/train.csv", ROOT / "data/check.csv", *sorted((ROOT / "data/synthetic").glob("*.csv"))]
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("is_correct") != "false" or not (r.get("ref_diagnosis") or "").strip():
                continue
            key = (r["subject"], r["topic"], r["language"])
            if len(picked.setdefault(key, [])) < PER_TOPIC:
                picked[key].append({k: r[k] for k in FIELDS})
    school = json.loads((ROOT / "data/demo_lessons_school.json").read_text(encoding="utf-8"))
    refs = json.loads((ROOT / "data/demo_school_refs.json").read_text(encoding="utf-8"))
    for x in school:
        for lang in ("ru", "kk"):
            task, correct, student = x[lang]
            d, hints, q = refs[x["topic"]][lang]
            picked[(x["sub"], x["topic"], lang)] = [dict(
                subject=x["sub"], language=lang, topic=x["topic"], task=task, correct_answer=correct,
                student_answer=student, ref_diagnosis=d, ref_hints=" | ".join(hints), ref_check=q)]
    rows = [r for v in picked.values() for r in v]
    (ROOT / "app/demo_examples.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(len(rows), "examples,", len(picked), "topic-language pairs")


if __name__ == "__main__":
    main()
