"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.tutor import Tutor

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
