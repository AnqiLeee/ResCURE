# Training data format

Each line in a `*.jsonl` split is one supervised example (same schema used by `code/train_qwen35_lora_reply.py`).

| Field | Meaning |
|---|---|
| `id` | Unique example id |
| `session_id` | Anonymized session id |
| `turn_index` | Turn index within the session |
| `context` | Prior counselor/client turns (anonymized) |
| `utterance` | Current client turn (the resistant utterance) |
| `major` | Resistance family: `争辩` / `否认` / `回避` / `忽视` |
| `understanding` | Short functional account of that turn |
| `reply` | Counselor next-turn reply (training target) |
| `split` | `train` / `valid` / `test` |

Dialogue rendered for the model:

```text
{context}

来访者：{utterance}
```

`sample.jsonl` is the formal **arguing** vignette, including dialogue and the resistance type / understanding / reply.
To run training, place full splits here as `train.jsonl`, `valid.jsonl`, and `test.jsonl`.
