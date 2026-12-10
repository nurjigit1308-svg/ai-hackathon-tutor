"""ИИ-репетитор: промпт -> модель -> проверки -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Конвейер ответа:
  1. Формат входа — app/prompt_format.py (тот же, на котором дообучена модель).
  2. Генерация с JSON-схемой (грамматика llama.cpp): JSON не может сломаться.
  3. Проверки: строгая утечка ответа (app/guard.py) и язык записи.
  4. Если проверка не прошла — одна повторная генерация, затем вычистка
     предложений с утечкой, в крайнем случае — безопасный ответ без утечки.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.guard import language_ok, scrub, strict_leak, text_ok
from app.leak import is_same_answer
from app.prompt_format import RESPONSE_SCHEMA, build_messages

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- few-shot

def load_fewshot(path: Path | None = None, k: int = 0) -> list[dict]:
    """k примеров с эталонами из открытого CSV (после дообучения не нужны: k=0)."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    picked, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct") == "false" \
                    and row["language"] not in seen:
                picked.append(row)
                seen.add(row["language"])
            if len(picked) >= k:
                break
    return picked


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


# ---------------------------------------------------------------- безопасные ответы

SAFE = {
    "ru": {
        "right_d": "Ответ верный: ты правильно применил нужную формулу и аккуратно довёл вычисления до конца.",
        "right_h": ["Ещё раз проговори, какой закон или формулу ты использовал и почему она подходит",
                    "Проверь, что единицы измерения и округление соответствуют условию"],
        "right_q": "Изменится ли твой ответ, если одно из данных в условии увеличить вдвое, и как?",
        "wrong_d": "Ответ неверный: в одном из шагов решения применена не та формула или допущена ошибка в вычислениях.",
        "wrong_h": ["Выпиши из условия все данные и то, что нужно найти",
                    "Вспомни формулу или закон, который связывает эти величины, и проверь, подходит ли он к условию",
                    "Подставь числа по шагам, следи за знаками, единицами измерения и округлением"],
        "wrong_q": "Если подставить твой ответ обратно в условие задачи, выполняются ли все условия?",
    },
    "kk": {
        "right_d": "Жауабың дұрыс: қажетті формуланы дұрыс қолданып, есептеуді соңына дейін ұқыпты жеткіздің.",
        "right_h": ["Қандай заңды немесе формуланы қолданғаныңды және неге ол сәйкес келетінін қайта айтып бер",
                    "Өлшем бірліктері мен дөңгелектеу шартқа сәйкес екенін тексер"],
        "right_q": "Шарттағы бір шаманы екі есе үлкейтсек, жауабың қалай өзгереді?",
        "wrong_d": "Жауабың дұрыс емес: шешудің бір қадамында қате формула қолданылған немесе есептеуде қате кеткен.",
        "wrong_h": ["Шарттан барлық берілгендерді және не табу керегін жазып ал",
                    "Осы шамаларды байланыстыратын формуланы немесе заңды еске түсіріп, оның шартқа сәйкес келетінін тексер",
                    "Сандарды қадам бойынша қой, таңбаларды, өлшем бірліктерін және дөңгелектеуді қадағала"],
        "wrong_q": "Жауабыңды есептің шартына қайта қойсаң, барлық шарттар орындала ма?",
    },
}


def safe_answer(row: dict) -> TutorAnswer:
    s = SAFE["kk" if row.get("language") == "kk" else "ru"]
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return TutorAnswer(s["right_d"], list(s["right_h"]), s["right_q"])
    return TutorAnswer(s["wrong_d"], list(s["wrong_h"]), s["wrong_q"])


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: безопасный шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0,
                 seed: int = 0) -> str:
        return json.dumps(safe_answer(row).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError, OSError):
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "300"))

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0,
                 seed: int = 0) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=temperature > 0,
                                      temperature=temperature or None)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "300"))
        self.use_schema = os.getenv("JSON_SCHEMA", "1") == "1"

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0,
                 seed: int = 0) -> str:
        body = {
            "messages": build_messages(row, fewshot),
            "temperature": temperature, "seed": seed, "max_tokens": self.max_tokens,
            "repeat_penalty": 1.05,
            "cache_prompt": True,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "tutor", "schema": RESPONSE_SCHEMA}}
        resp = self.session.post(self.url, timeout=25, json=body)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


# ---------------------------------------------------------------- репетитор

class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "0")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)
        # если первая генерация уже заняла столько секунд, повтор не делаем
        self.retry_budget_s = float(os.getenv("RETRY_BUDGET_S", "9"))

    @staticmethod
    def problems(ans: TutorAnswer | None, row: dict) -> list[str]:
        if ans is None or not ans.diagnosis or len(ans.hint_steps) < 2 or not ans.check_question:
            return ["format"]
        out = []
        if not is_same_answer(row["student_answer"], row["correct_answer"]) and \
                strict_leak(ans.text(), row["correct_answer"], row["task"], row["student_answer"]):
            out.append("leak")
        if not language_ok(ans.text(), row.get("language", "ru")):
            out.append("lang")
        elif not text_ok(ans.text(), row["task"], row.get("language", "ru")):
            out.append("text")   # слова-призраки или английские вставки
        return out

    def _finalize(self, ans: TutorAnswer | None, row: dict) -> TutorAnswer:
        """Последний рубеж: вычищаем утечки по предложениям, недостающее берём из безопасного ответа."""
        safe = safe_answer(row)
        if ans is None or not language_ok(ans.text() or "x", row.get("language", "ru")):
            return safe
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            return ans if not self.problems(ans, row) else safe
        c, t, s = row["correct_answer"], row["task"], row["student_answer"]
        diagnosis = scrub(ans.diagnosis, c, t, s) or safe.diagnosis
        hints = [h for h in (scrub(h, c, t, s) for h in ans.hint_steps) if len(h) > 8]
        for h in safe.hint_steps:
            if len(hints) >= 2:
                break
            hints.append(h)
        check = scrub(ans.check_question, c, t, s) or safe.check_question
        fixed = TutorAnswer(diagnosis, hints[:4], check)
        return fixed if not self.problems(fixed, row) else safe

    def answer(self, row: dict, fewshot: list[dict] | None = None) -> tuple[TutorAnswer | None, str]:
        """Возвращает (разобранный ответ, сырой текст модели).

        fewshot — образцы разбора для этого запроса (демо: похожая тема); по умолчанию — общие.
        """
        shots = self.fewshot if fewshot is None else fewshot
        start = time.perf_counter()
        raw = self.backend.generate(row, shots)
        parsed = parse_answer(raw)
        if not self.problems(parsed, row):
            return parsed, raw
        if time.perf_counter() - start < self.retry_budget_s:
            raw2 = self.backend.generate(row, shots, temperature=0.7, seed=7)
            parsed2 = parse_answer(raw2)
            if not self.problems(parsed2, row):
                return parsed2, raw2
            if parsed is None:
                parsed, raw = parsed2, raw2
        return self._finalize(parsed, row), raw
