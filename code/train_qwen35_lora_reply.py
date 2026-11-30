"""LoRA-finetune Qwen3.5-9B for resistance-aware counselor replies.

Given the dialogue (session context plus the current client utterance), the
model outputs resistance type, a short understanding, and the next counselor
reply. Train for several epochs, stop early on validation loss, then test the
best checkpoint. Thinking is off. Fine subtype labels are not used.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
import os

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

PKG = Path(__file__).resolve().parents[1]
DATA = PKG / "data" / "training"
MODEL = Path(os.environ.get("RESCURE_BASE_MODEL", "Qwen/Qwen3.5-9B"))
OUT_ROOT = PKG / "outputs" / "sft"
SEED = 20261110
MAX_LENGTH = 2048
MAX_NEW_TOKENS = 192
EPOCHS = 5
PATIENCE = 2

TASK = {
    "system": (
        "你是一名心理咨询师，正在和来访者进行咨询。请根据已经发生的对话，"
        "先判断来访者最后一句属于哪一种阻抗类型，再写出对这句阻抗的理解，"
        "最后给出你作为咨询师的下一句回复。阻抗类型只能是：争辩、否认、回避、忽视。"
        "理解只依据对话里已经写出的内容。只按下面的格式输出，不要解释：\n"
        "阻抗类型：<四类之一>\n理解：<你的理解>\n咨询师回复：<下一句回复>"
    ),
    "user": "对话：\n{dialogue}",
    "target": "阻抗类型：{major}\n理解：{understanding}\n咨询师回复：{reply}",
    "inputs": ("dialogue",),
    "outputs": ("major", "understanding", "reply"),
    "max_new_tokens": 512,
}


def dialogue_of(row: dict) -> str:
    context = (row.get("context") or "").strip()
    utterance = (row.get("utterance") or "").strip()
    if context:
        return f"{context}\n\n来访者：{utterance}"
    return f"来访者：{utterance}"


def load_split(name: str) -> list[dict]:
    path = DATA / f"{name}.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def apply_chat(tokenizer, messages: list[dict], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )


def render(tokenizer, spec: dict, row: dict) -> tuple[str, str]:
    fields = {
        "dialogue": dialogue_of(row),
        "major": row["major"],
        "understanding": row["understanding"],
        "reply": row["reply"],
    }
    messages = [
        {"role": "system", "content": spec["system"]},
        {"role": "user", "content": spec["user"].format(**fields)},
    ]
    prompt = apply_chat(tokenizer, messages, True)
    full = apply_chat(
        tokenizer,
        messages + [{"role": "assistant", "content": spec["target"].format(**fields)}],
        False,
    )
    return prompt, full


class SftDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, spec: dict):
        self.rows = []
        self.truncated = 0
        for row in rows:
            prompt, full = render(tokenizer, spec, row)
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError(f"提示词不是完整序列的前缀: {row['id']}")
            prompt_len = len(prompt_ids)
            if len(full_ids) > MAX_LENGTH:
                overflow = len(full_ids) - MAX_LENGTH
                full_ids = full_ids[overflow:]
                prompt_len = max(0, prompt_len - overflow)
                self.truncated += 1
            labels = [-100] * prompt_len + full_ids[prompt_len:]
            self.rows.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        width = max(len(feature["input_ids"]) for feature in features)
        if width % 8:
            width += 8 - width % 8
        input_ids, labels, mask = [], [], []
        for feature in features:
            pad = width - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_id] * pad)
            labels.append(feature["labels"] + [-100] * pad)
            mask.append(feature["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def lcs_len(left: str, right: str) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for char in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if char == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, gold: str) -> float:
    if not prediction or not gold:
        return 0.0
    common = lcs_len(prediction, gold)
    precision = common / len(prediction)
    recall = common / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def han_count(text: str) -> int:
    return sum(1 for char in text if "\u4e00" <= char <= "\u9fff")


def clean_generation(text: str) -> str:
    raw = text or ""
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[-1]
    return raw.replace("<|im_end|>", "").strip()


FIELD_MARKERS = (
    ("major", "阻抗类型："),
    ("understanding", "理解："),
    ("reply", "咨询师回复："),
)


def parse_output(text: str, outputs: tuple[str, ...]) -> dict[str, str]:
    if outputs == ("reply",):
        return {"reply": text.strip()}
    positions = []
    for name, marker in FIELD_MARKERS:
        if name not in outputs:
            continue
        index = text.find(marker)
        if index >= 0:
            positions.append((index, name, marker))
    positions.sort()
    found = {name: "" for name in outputs}
    for order, (index, name, marker) in enumerate(positions):
        start = index + len(marker)
        end = positions[order + 1][0] if order + 1 < len(positions) else len(text)
        found[name] = text[start:end].strip()
    if "reply" in outputs and not found["reply"] and "reply" not in {name for _, name, _ in positions}:
        found["reply"] = text.strip()
    return found


def load_model(base: Path):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(base), trust_remote_code=True)
    arch = (getattr(config, "architectures", None) or [""])[0]
    common = dict(dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa")
    if "ConditionalGeneration" in arch or "ImageTextToText" in arch:
        model = AutoModelForImageTextToText.from_pretrained(str(base), **common)
        targets = (
            r"model\.language_model\..*\.(?:q_proj|k_proj|v_proj|o_proj|"
            r"gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a)$"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(str(base), **common)
        targets = r".*\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model


def generate_test(model, tokenizer, spec: dict, rows: list[dict], out_path: Path, batch_size: int = 4) -> dict:
    model.eval()
    model.config.use_cache = True
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = next(model.parameters()).device
    predictions = []
    prompts = []
    for row in rows:
        prompt, _ = render(tokenizer, spec, row)
        prompts.append(prompt)
    for start in range(0, len(rows), batch_size):
        chunk_rows = rows[start : start + batch_size]
        chunk_prompts = prompts[start : start + batch_size]
        encoded = tokenizer(
            chunk_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                max_new_tokens=spec.get("max_new_tokens", MAX_NEW_TOKENS),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        width = encoded["input_ids"].shape[1]
        for row, sequence in zip(chunk_rows, output):
            raw = tokenizer.decode(sequence[width:], skip_special_tokens=False)
            text = clean_generation(raw)
            parsed = parse_output(text, spec["outputs"])
            pred_reply = parsed.get("reply", "")
            record = {
                "id": row["id"],
                "major": row["major"],
                "understanding": row["understanding"],
                "reply": row["reply"],
                "prediction": text,
                "pred_major": parsed.get("major", ""),
                "pred_understanding": parsed.get("understanding", ""),
                "pred_reply": pred_reply,
                "rouge_l": round(rouge_l(pred_reply, row["reply"]), 4),
                "exact": pred_reply == row["reply"],
            }
            if "understanding" in spec["outputs"]:
                record["understanding_rouge_l"] = round(
                    rouge_l(parsed.get("understanding", ""), row["understanding"]), 4
                )
            predictions.append(record)
        if (start // batch_size) % 20 == 0:
            print(f"测试生成 {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    out_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions) + "\n",
        encoding="utf-8",
    )
    scores = [item["rouge_l"] for item in predictions]
    summary = {
        "n": len(predictions),
        "rouge_l": round(sum(scores) / len(scores), 4),
        "exact_match": round(sum(item["exact"] for item in predictions) / len(predictions), 4),
        "pred_han_mean": round(sum(han_count(item["pred_reply"]) for item in predictions) / len(predictions), 2),
        "gold_han_mean": round(sum(han_count(item["reply"]) for item in predictions) / len(predictions), 2),
    }
    if "major" in spec["outputs"]:
        summary["type_accuracy"] = round(
            sum(item["pred_major"] == item["major"] for item in predictions) / len(predictions), 4
        )
    if "understanding" in spec["outputs"]:
        understanding_scores = [item["understanding_rouge_l"] for item in predictions]
        summary["understanding_rouge_l"] = round(sum(understanding_scores) / len(understanding_scores), 4)
        summary["pred_understanding_han_mean"] = round(
            sum(han_count(item["pred_understanding"]) for item in predictions) / len(predictions), 2
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--base-model", type=Path, default=MODEL)
    parser.add_argument("--train-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=0,
        help="Validate and save every N steps. 0 keeps the original once-per-epoch schedule.",
    )
    args = parser.parse_args()
    spec = TASK
    base = args.base_model
    out_dir = args.output_root
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "test_summary.json"
    if summary_path.exists():
        print("已有测试结果，跳过。", flush=True)
        return

    random.seed(SEED)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_rows = load_split("train")
    valid_rows = load_split("valid")
    test_rows = load_split("test")
    train_data = SftDataset(train_rows, tokenizer, spec)
    valid_data = SftDataset(valid_rows, tokenizer, spec)
    steps_per_epoch = math.ceil(len(train_data) / (args.train_batch * args.grad_accum))
    if args.eval_steps > 0:
        # Patience counts validation checks. Every 50 steps, stop after 2 checks without improvement.
        patience = PATIENCE
        schedule = {
            "eval_strategy": "steps",
            "save_strategy": "steps",
            "eval_steps": args.eval_steps,
            "save_steps": args.eval_steps,
        }
    else:
        patience = PATIENCE
        schedule = {"eval_strategy": "epoch", "save_strategy": "epoch"}
    print(
        f"训练 {len(train_data)} 验证 {len(valid_data)} 测试 {len(test_rows)} "
        f"截断 {train_data.truncated + valid_data.truncated} "
        f"每epoch {steps_per_epoch}步 验证 {schedule['eval_strategy']} 早停耐心 {patience}",
        flush=True,
    )
    (out_dir / "task.json").write_text(
        json.dumps(
            {
                "base_model": str(base),
                "train_batch": args.train_batch,
                "grad_accum": args.grad_accum,
                "dialogue": "context + 来访者当前句",
                "inputs": spec["inputs"],
                "outputs": spec["outputs"],
                "system": spec["system"],
                "user": spec["user"],
                "target": spec["target"],
                "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
                "epochs": EPOCHS,
                "patience_epochs": PATIENCE,
                "early_stopping_patience": patience,
                "steps_per_epoch": steps_per_epoch,
                "eval_steps": args.eval_steps or None,
                "eval_strategy": schedule["eval_strategy"],
                "seed": SEED,
                "thinking": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    model = load_model(base)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            num_train_epochs=EPOCHS,
            per_device_train_batch_size=args.train_batch,
            per_device_eval_batch_size=args.train_batch,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=1e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            bf16=True,
            logging_steps=20,
            **schedule,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_total_limit=2,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
            seed=SEED,
            data_seed=SEED,
            remove_unused_columns=False,
            dataloader_num_workers=2,
            optim="adamw_torch",
            max_grad_norm=1.0,
            ddp_find_unused_parameters=False,
        ),
        train_dataset=train_data,
        eval_dataset=valid_data,
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    trainer.train()
    trainer.save_model(str(out_dir / "best"))
    tokenizer.save_pretrained(str(out_dir / "best"))
    valid_metrics = trainer.evaluate()
    test_data = SftDataset(test_rows, tokenizer, spec)
    test_loss = trainer.evaluate(test_data)
    print(f"验证损失 {valid_metrics['eval_loss']:.4f} 测试损失 {test_loss['eval_loss']:.4f}", flush=True)
    generation = generate_test(trainer.model, tokenizer, spec, test_rows, out_dir / "test_predictions.jsonl")
    summary = {
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_valid_loss": trainer.state.best_metric,
        "valid": valid_metrics,
        "test_loss": test_loss,
        "generation": generation,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**generation, "test_loss": test_loss["eval_loss"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
