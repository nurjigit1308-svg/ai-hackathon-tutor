#!/usr/bin/env bash
# Сборка GGUF из слитой модели той же версией llama.cpp, что в базовом образе (b13075),
# квантование и быстрая проверка генерации на CPU.
#   bash kaggle/build_gguf.sh /kaggle/working/merged /kaggle/working
set -euo pipefail

MERGED="${1:-/kaggle/working/merged}"
OUT="${2:-/kaggle/working}"
TAG="${LLAMA_TAG:-b13075}"
WORK="${OUT}/llama-${TAG}"

if [ ! -d "${WORK}/src" ]; then
  git clone --depth 1 --branch "${TAG}" https://github.com/ggml-org/llama.cpp "${WORK}/src"
fi
if [ ! -x "${WORK}/bin/llama-quantize" ]; then
  mkdir -p "${WORK}/bin"
  curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/llama-${TAG}-bin-ubuntu-x64.tar.gz" \
    | tar xz -C "${WORK}/bin" --strip-components=1 || true
  q="$(find "${WORK}/bin" -type f -name llama-quantize | head -n1)"
  [ "$q" != "${WORK}/bin/llama-quantize" ] && cp -r "$(dirname "$q")"/* "${WORK}/bin/"
  chmod +x "${WORK}/bin"/*
fi
export LD_LIBRARY_PATH="${WORK}/bin:${LD_LIBRARY_PATH:-}"

pip install -q "${WORK}/src/gguf-py" sentencepiece

python "${WORK}/src/convert_hf_to_gguf.py" "${MERGED}" --outtype f16 --outfile "${OUT}/model-f16.gguf"

for q in Q8_0 Q4_K_M Q4_0; do
  "${WORK}/bin/llama-quantize" "${OUT}/model-f16.gguf" "${OUT}/model-${q}.gguf" "${q}"
done
ls -la "${OUT}"/*.gguf

# Проверка: модель грузится и отвечает JSON-ом
"${WORK}/bin/llama-server" -m "${OUT}/model-Q8_0.gguf" --port 8099 -t 4 -c 2048 --log-disable &
SRV=$!
for _ in $(seq 1 90); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; sleep 1; done
cd "$(dirname "$0")/.."
python - <<'EOF'
import csv, json, requests, time
from app.prompt_format import build_messages, RESPONSE_SCHEMA
rows = list(csv.DictReader(open("data/check.csv", encoding="utf-8")))[:4]
for r in rows:
    t = time.time()
    resp = requests.post("http://127.0.0.1:8099/v1/chat/completions", json={
        "messages": build_messages(r), "temperature": 0, "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"schema": RESPONSE_SCHEMA}},
    }, timeout=120).json()
    print(f"{time.time()-t:.1f}s [{r['language']}] верный={r['correct_answer']} ученик={r['student_answer']}")
    print("   ", resp["choices"][0]["message"]["content"])
EOF
kill $SRV || true
sha256sum "${OUT}"/model-*.gguf
