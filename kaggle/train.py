"""LoRA-дообучение Qwen3.5-0.8B на ответах репетитора и слияние весов.

Запуск (из корня репозитория, на Kaggle GPU):
  python kaggle/train.py --data data/train.csv data/synthetic/*.csv --out /kaggle/working/merged

Формат входа берётся из app/prompt_format.py — тот же, что видит сервис.
Потери считаются только на JSON-ответе репетитора (промпт замаскирован).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.prompt_format import build_messages, reference_json  # noqa: E402

BASE_MODEL = "Qwen/Qwen3.5-0.8B"


def load_rows(patterns: list[str]) -> list[dict]:
    rows = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with open(path, encoding="utf-8") as f:
                part = [r for r in csv.DictReader(f)
                        if r.get("ref_diagnosis") and r.get("ref_hints") and r.get("ref_check")]
            print(f"  {path}: {len(part)} записей")
            rows.extend(part)
    return rows


def load_model(model_id: str, dtype):
    try:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        kind = "image-text-to-text"
    except Exception as exc:  # noqa: BLE001
        print("ImageTextToText не загрузился, пробую CausalLM:", exc)
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        kind = "causal-lm"
    return model, kind


class TutorDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len: int):
        self.items = []
        skipped = 0
        for row in rows:
            prompt = tokenizer.apply_chat_template(
                build_messages(row), tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
            answer = reference_json(row) + "<|im_end|>\n"
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
            ids = p_ids + a_ids
            if len(ids) > max_len:
                skipped += 1
                continue
            labels = [-100] * len(p_ids) + a_ids
            self.items.append((ids, labels))
        print(f"  примеров: {len(self.items)}, пропущено длинных: {skipped}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id: int):
    n = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        attn[i, :len(ids)] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def lora_targets(model) -> list[str]:
    """Все Linear-слои языковой части (без визуального энкодера и lm_head)."""
    names = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and "visual" not in name and "vision" not in name \
                and not name.endswith("lm_head"):
            names.append(name)
    leaves = sorted({n.split(".")[-1] for n in names})
    print("  LoRA-слои:", leaves, f"({len(names)} шт.)")
    return names


@torch.no_grad()
def sample(model, tokenizer, rows, device, n=4):
    model.eval()
    for row in rows[:n]:
        prompt = tokenizer.apply_chat_template(build_messages(row), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        out = model.generate(**enc, max_new_tokens=220, do_sample=False)
        text = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n[{row['language']}] {row['task'][:90]}\n  верный={row['correct_answer']} "
              f"ученик={row['student_answer']}\n  -> {text}")
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/train.csv"])
    ap.add_argument("--eval", default="data/check.csv")
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--out", default="/kaggle/working/merged")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    # словарь Qwen3.5 ~248k токенов: logits пачки 8×500 в fp32 занимают ~4 ГБ,
    # поэтому пачка маленькая, а эффективный размер (batch×accum = 16) — за счёт накопления
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    # темы, которые не показываем модели: на них честно меряем перенос на новые темы
    ap.add_argument("--holdout-topics", nargs="*", default=[])
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    print("Данные:")
    rows = load_rows(args.data)
    if args.holdout_topics:
        before = len(rows)
        rows = [r for r in rows if r.get("topic") not in set(args.holdout_topics)]
        print(f"holdout: убрано {before - len(rows)} записей по темам {args.holdout_topics}")
    random.shuffle(rows)
    eval_rows = load_rows([args.eval]) if args.eval else []

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # T4 не умеет bf16, а fp16 у линейного внимания Qwen3.5 может переполняться:
    # для модели 0.8B хватает fp32 — это надёжнее.
    model, kind = load_model(args.base, torch.float32)
    print("Класс модели:", kind, type(model).__name__)
    model.to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    cfg = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
                     target_modules=lora_targets(model), bias="none")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    ds = TutorDataset(rows, tokenizer, args.max_len)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    collate_fn=lambda b: collate(b, pad_id))
    steps = math.ceil(len(dl) * args.epochs / args.accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * steps)), steps)

    print(f"\nОбучение: {steps} шагов оптимизатора")
    model.train()
    step, micro, t0, running = 0, 0, time.time(), 0.0
    total_micro = int(len(dl) * args.epochs)
    while micro < total_micro:
        for batch in dl:
            if micro >= total_micro:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.accum
            loss.backward()
            running += loss.item()
            micro += 1
            if micro % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == steps:
                    print(f"  шаг {step}/{steps}  loss {running / 10:.4f}  "
                          f"{(time.time() - t0) / 60:.1f} мин", flush=True)
                    running = 0.0

    model.config.use_cache = True
    sample(model, tokenizer, eval_rows or rows, device)

    print("\nСлияние LoRA с базовой моделью...")
    merged = model.merge_and_unload()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    merged.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)

    # Остальные файлы базовой модели (chat_template, processor и т. п.) — для конвертера GGUF
    from huggingface_hub import snapshot_download
    base_dir = Path(snapshot_download(args.base, allow_patterns=["*.json", "*.jinja", "*.txt"]))
    for f in base_dir.iterdir():
        if f.suffix in {".json", ".jinja", ".txt"} and not (out / f.name).exists() \
                and "safetensors" not in f.name:
            shutil.copy(f, out / f.name)
    # config.json берём от базы: в нём та же архитектура, что ждёт convert_hf_to_gguf.py
    shutil.copy(base_dir / "config.json", out / "config.json")
    json.dump(vars(args), open(out / "train_args.json", "w"), ensure_ascii=False, indent=2)
    print("Готово:", out, sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
