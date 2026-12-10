"""Собирает kaggle/tutor-lora.ipynb: python kaggle/make_notebook.py <repo_url> [v1|v2]

Профиль задаёт коммит репозитория и настройки, с которыми обучена модель из релиза:
  v1 — релиз v1.0: коммит 6b1c29e, 2 эпохи, все темы;
  v2 — 1 эпоха, синтетика по информатике, 3 темы отложены для проверки переноса.
"""

import json
import sys
from pathlib import Path

REPO = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/USER/ai-hackathon-tutor.git"
PROFILE = sys.argv[2] if len(sys.argv) > 2 else "v1"
PROFILES = {
    "v1": dict(ref="6b1c29e", epochs=2, holdout=[]),
    "v2": dict(ref="main", epochs=1, holdout=["операции со стеком", "рекуррентная функция", "алгоритм Евклида"]),
}
P = PROFILES[PROFILE]

cells = [
    ("markdown", """# AI Tutor: LoRA-дообучение Qwen3.5-0.8B → model.gguf

Настройки ноутбука: **Accelerator — GPU T4 x2**, **Internet — On**. Затем **Run All**.

Что делает ноутбук:
1. Клонирует репозиторий команды (код, данные, промпт).
2. Дообучает Qwen3.5-0.8B методом LoRA на `data/train.csv` и синтетике `data/synthetic/*.csv`
   (формат входа — `app/prompt_format.py`, тот же, что в сервисе).
3. Сливает LoRA с базой и собирает GGUF той же версией llama.cpp, что в базовом образе (b13075):
   `model-Q8_0.gguf`, `model-Q4_K_M.gguf`, `model-Q4_0.gguf`.
4. Проверяет, что GGUF грузится в llama-server и отвечает JSON-ом.

Готовый файл для образа — `/kaggle/working/model.gguf` (в Output)."""),
    ("code", f"""REPO_URL = "{REPO}"
REPO_REF = "{P['ref']}"   # коммит, с которого обучена модель релиза {PROFILE} — так результат воспроизводится
QUANT = "Q4_K_M"   # какой GGUF положить в model.gguf: Q8_0 / Q4_K_M / Q4_0
EPOCHS = {P['epochs']}
# темы синтетики, которые модель не видит: на них меряем перенос на новые темы (tools/review.py)
HOLDOUT = {P['holdout']!r}
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
    ("code", """%cd /kaggle/working
!rm -rf repo && git clone -q $REPO_URL repo
%cd /kaggle/working/repo
!git -c advice.detachedHead=false checkout -q $REPO_REF
!git log -1 --oneline"""),
    ("code", """!pip install -q -U "transformers>=4.57" "peft>=0.17" accelerate huggingface_hub
import transformers, peft, torch
print(transformers.__version__, peft.__version__, torch.__version__)"""),
    ("code", """import os, subprocess
# subprocess с check=True: при ошибке ноутбук останавливается сразу, а не идёт дальше
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run(["python", "kaggle/train.py", "--data", "data/train.csv", "data/synthetic/*.csv",
                "--out", "/kaggle/working/merged", "--epochs", str(EPOCHS)]
               + (["--holdout-topics", *HOLDOUT] if HOLDOUT else []),   # флаг есть в train.py только с v2
               check=True, env=env)"""),
    ("code", """subprocess.run(["bash", "kaggle/build_gguf.sh", "/kaggle/working/merged", "/kaggle/working"], check=True)"""),
    ("code", """import shutil, hashlib, os
src = f"/kaggle/working/model-{QUANT}.gguf"
shutil.copy(src, "/kaggle/working/model.gguf")
h = hashlib.sha256(open("/kaggle/working/model.gguf", "rb").read()).hexdigest()
print("model.gguf <-", src, os.path.getsize(src) // 2**20, "MiB, sha256", h)
# лишнее из Output убираем, чтобы скачивать было быстро
shutil.rmtree("/kaggle/working/merged", ignore_errors=True)
shutil.rmtree("/kaggle/working/llama-b13075", ignore_errors=True)
for f in ("model-f16.gguf",):
    p = f"/kaggle/working/{f}"
    if os.path.exists(p): os.remove(p)
!ls -la /kaggle/working"""),
]

nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in cells
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                   "isGpuEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).with_name("tutor-lora.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
