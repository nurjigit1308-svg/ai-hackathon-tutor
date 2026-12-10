"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import re

from app.examples import index
from app.guard import strict_leak
from app.prompt_format import split_hints
from app.solver import fmt_all, matches, round_step, same_answer, solve
from app.tutor import Tutor, safe_answer

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


DEMO_HTML = (Path(__file__).with_name("demo.html")).read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def demo():
    """Демо-страница для питча: форма -> POST /tutor."""
    return DEMO_HTML


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()


# ---- Только для демо-страницы. POST /tutor (его проверяет жюри) не меняется. ----

UNKNOWN = "неизвестен"   # верного ответа нет: ученик ввёл свою задачу
DONT_KNOW = {"ru": "не знаю", "kk": "білмеймін"}


class DemoRequest(BaseModel):
    language: str
    task: str
    subject: str | None = None
    student_answer: str | None = None   # пусто — ученик попросил объяснить тему
    correct_answer: str | None = None   # есть только у уроков из библиотеки


@app.post("/demo/tutor")
def demo_tutor(req: DemoRequest):
    """Как /tutor, но перед задачей модель видит проверенный разбор похожей темы из наших данных."""
    lang = "kk" if req.language == "kk" else "ru"
    ex, score = index().best(req.task, lang, req.subject)
    subject = req.subject or (ex["subject"] if ex else "math")
    given = bool((req.correct_answer or "").strip())
    # Своя задача ученика: для типовых задач верный ответ вычисляем кодом (app/solver.py).
    solved = None if given else solve(req.task)
    if not given and solved is None:
        _log_unsolved(req.task)
    known = given or solved is not None
    correct = req.correct_answer if given else (fmt_all(solved) if solved else UNKNOWN)
    student = (req.student_answer or "").strip()
    if student and known and (same_answer(student, correct) if given else matches(student, solved, round_step(req.task))):
        # Ответ верный — модель не нужна, хвалим сразу.
        return {"right": True, "known": True, "diagnosis": "", "hint_steps": [], "check_question": "",
                "topic": ex["topic"] if ex else None, "similarity": round(score, 2)}
    row = {"subject": subject, "language": lang, "task": req.task,
           "correct_answer": correct, "student_answer": student or DONT_KNOW[lang]}
    parsed, _ = tutor.answer(row, fewshot=[ex] if ex else [])
    out = parsed.to_dict() if parsed else {"diagnosis": "", "hint_steps": [], "check_question": ""}
    source = "model"
    # Модель не справилась (сработал общий шаблон), а тема узнана уверенно —
    # показываем проверенные шаги этой темы из наших данных.
    if ex and score >= SURE and out["hint_steps"] == safe_answer(row).hint_steps:
        steps = method_steps(ex, req.task)
        if len(steps) >= 2 and not (known and strict_leak(" ".join(steps), row["correct_answer"],
                                                          req.task, row["student_answer"])):
            out["hint_steps"], source = steps, "library"
    out.update(right=False, known=known, topic=ex["topic"] if ex else None, similarity=round(score, 2), source=source)
    return out


SURE = 0.6
UNSOLVED = Path(__file__).resolve().parent.parent / "reports" / "unsolved_tasks.txt"


def _log_unsolved(task: str) -> None:
    """Задачи, которые решатель не узнал, — локально, чтобы знать, какие типы добавить."""
    try:
        UNSOLVED.parent.mkdir(exist_ok=True)
        with UNSOLVED.open("a", encoding="utf-8") as fh:
            fh.write(task.replace("\n", " ") + "\n")
    except OSError:
        pass   # в образе файловая система только для чтения — просто не пишем
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def method_steps(ex: dict, task: str) -> list[str]:
    """Шаги образца без чисел из его собственного условия (чужие числа только запутают)."""
    own = set(_NUM.findall(task))
    return [h for h in split_hints(ex["ref_hints"]) if all(n in own for n in _NUM.findall(h))]
