#!/usr/bin/env python3
"""Automatic metrics for finished LoRA test predictions.

Type: accuracy, per-class precision/recall/F1, macro and weighted F1, confusion.
Understanding and reply: corpus BLEU (character), chrF, mean char ROUGE-1/2/L.
No LLM-as-judge (Flash/Pro) scoring is used here.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
OUT_ROOT = PKG / "outputs" / "sft"
EVAL_DIR = OUT_ROOT / "eval"
MAJORS = ["争辩", "否认", "回避", "忽视"]
PRED_PATH = OUT_ROOT / "test_predictions.jsonl"


def clean(text: str) -> str:
    text = text or ""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text)
    text = re.sub(r"<\|[^|]+?\|>", "", text)
    return text.strip()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def ngrams(text: str, n: int) -> Counter:
    chars = list(text)
    if len(chars) < n:
        return Counter()
    return Counter(tuple(chars[i : i + n]) for i in range(len(chars) - n + 1))


def rouge_n(pred: str, gold: str, n: int) -> float:
    p = ngrams(pred, n)
    g = ngrams(gold, n)
    if not p or not g:
        return 1.0 if pred == gold else 0.0
    overlap = sum((p & g).values())
    prec = overlap / sum(p.values())
    rec = overlap / sum(g.values())
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def lcs(a: str, b: str) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, gold: str) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    common = lcs(pred, gold)
    prec = common / len(pred)
    rec = common / len(gold)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def generation_metrics(preds: list[str], golds: list[str]) -> dict:
    from sacrebleu.metrics import BLEU, CHRF

    pairs = [(p, g) for p, g in zip(preds, golds)]
    hyps = [p for p, _ in pairs]
    refs = [g for _, g in pairs]
    bleu = BLEU(tokenize="char", effective_order=True)
    chrf = CHRF(word_order=2, char_order=6)
    return {
        "n": len(pairs),
        "bleu_char": bleu.corpus_score(hyps, [refs]).score,
        "chrf": chrf.corpus_score(hyps, [refs]).score,
        "rouge1": mean([rouge_n(p, g, 1) for p, g in pairs]),
        "rouge2": mean([rouge_n(p, g, 2) for p, g in pairs]),
        "rougeL": mean([rouge_l(p, g) for p, g in pairs]),
        "exact": mean([1.0 if p == g else 0.0 for p, g in pairs]),
        "pred_chars_mean": mean([len(p) for p in hyps]),
        "gold_chars_mean": mean([len(g) for g in refs]),
    }


def classification_metrics(golds: list[str], preds: list[str], labels: list[str]) -> dict:
    labels = [lab for lab in labels if any(g == lab or p == lab for g, p in zip(golds, preds))]
    per = {}
    f1s = []
    supports = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(golds, preds))
        fp = sum(g != lab and p == lab for g, p in zip(golds, preds))
        fn = sum(g == lab and p != lab for g, p in zip(golds, preds))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        support = sum(g == lab for g in golds)
        per[lab] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
        }
        f1s.append(f1)
        supports.append(support)
    n = len(golds)
    confusion = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(golds, preds):
        if g in confusion and p in confusion[g]:
            confusion[g][p] += 1
    return {
        "n": n,
        "accuracy": sum(g == p for g, p in zip(golds, preds)) / n if n else 0.0,
        "macro_f1": mean(f1s),
        "weighted_f1": sum(f * s for f, s in zip(f1s, supports)) / sum(supports) if supports else 0.0,
        "per_class": per,
        "confusion": confusion,
    }


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if not PRED_PATH.exists():
        raise SystemExit(f"Missing predictions: {PRED_PATH}")
    rows = load_jsonl(PRED_PATH)
    item = {"n": len(rows)}
    majors_gold = [r.get("major") for r in rows]
    majors_pred = [clean(r.get("pred_major") or "") for r in rows]
    if sum(bool(p) for p in majors_pred) >= len(rows) * 0.5:
        item["type"] = classification_metrics(majors_gold, majors_pred, MAJORS)
    und_pred = [clean(r.get("pred_understanding") or "") for r in rows]
    und_gold = [clean(r.get("understanding") or "") for r in rows]
    if sum(bool(p) for p in und_pred) >= len(rows) * 0.5:
        item["understanding"] = generation_metrics(und_pred, und_gold)
    reply_pred = [clean(r.get("pred_reply") or r.get("prediction") or "") for r in rows]
    reply_gold = [clean(r.get("reply") or "") for r in rows]
    item["reply"] = generation_metrics(reply_pred, reply_gold)
    (EVAL_DIR / "metrics.json").write_text(
        json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(item, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
