"""Единый формат входа/выхода модели.

Используется и сервисом (app/tutor.py), и обучением (kaggle/train.py), чтобы модель
на CPU видела ровно тот же текст, на котором её дообучали.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.leak import is_same_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").strip()

SUBJECT_NAMES = {
    "ru": {"math": "математика", "physics": "физика", "chemistry": "химия",
           "informatics": "информатика"},
    "kk": {"math": "математика", "physics": "физика", "chemistry": "химия",
           "informatics": "информатика"},
}


def student_is_right(row: dict) -> bool:
    return is_same_answer(row["student_answer"], row["correct_answer"])


def user_message(row: dict) -> str:
    """Короткий вход: меньше токенов на входе — быстрее ответ на CPU."""
    lang = "kk" if row.get("language") == "kk" else "ru"
    subj = SUBJECT_NAMES[lang].get(row.get("subject", ""), row.get("subject", ""))
    verdict = "да" if student_is_right(row) else "нет"
    return (
        f"Язык: {lang}\nПредмет: {subj}\n"
        f"Задача: {row['task']}\n"
        f"Верный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}\n"
        f"Ответ ученика верный: {verdict}"
    )


def split_hints(text: str) -> list[str]:
    return [s.strip() for s in str(text).split("|") if s.strip()]


def reference_dict(row: dict) -> dict:
    return {
        "diagnosis": row["ref_diagnosis"].strip(),
        "hint_steps": split_hints(row["ref_hints"]),
        "check_question": row["ref_check"].strip(),
    }


def reference_json(row: dict) -> str:
    return json.dumps(reference_dict(row), ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot or []:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# JSON-схема ответа: llama-server превращает её в грамматику, и модель физически
# не может выдать сломанный JSON. maxLength страхует от зацикливания генерации.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "minLength": 10, "maxLength": 320},
        "hint_steps": {
            "type": "array",
            "items": {"type": "string", "minLength": 8, "maxLength": 240},
            "minItems": 2,
            "maxItems": 4,
        },
        "check_question": {"type": "string", "minLength": 8, "maxLength": 240},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}
