# Human–AI collaboration study data (anonymized)

No names, emails, free-text replies, or platform task IDs are included.
Subjects are remapped to opaque ids (`G1_S01`, …).

## Analysis-ready files

| File | Role |
|---|---|
| `person_level.csv` | 49 rows: `subject`, `condition` (G1/G2/G3), `baseline`, `post`, `delta` |
| `item_level.csv` | 392 rows (49×8 formal items): `subject`, `condition`, `scenario` (Q1–Q8), `baseline`, `score`, `resistance_type` |
| `participant_demographics.csv` | 49 rows: anonymized signup demographics, keyed by the same `subject` ids |

`baseline` is the person-level pre-task mean; `post` / item `score` are the effectiveness ratings used in the primary analyses; `delta = post − baseline`.

Primary inference is the baseline-adjusted LMM on `item_level.csv`
(condition + baseline; random intercepts for subject and scenario),
with ANCOVA and Kruskal–Wallis on `person_level.csv` as robustness checks.

### Signup demographics (`participant_demographics.csv`)

Derived from the study signup form for the same 49 analyzed participants.

**Removed:** names, emails, interview names, platform task ids, match notes.

**Retained:**

| Column | Meaning |
|---|---|
| `subject` | Anonymized id (joins to `person_level.csv`) |
| `condition` | G1 / G2 / G3 |
| `性别` | Gender |
| `年龄` | Age |
| `最高学历` | Highest education |
| `执业状态` | Practice status |
| `咨询年限` | Years of counseling experience |
| `咨询时长_小时` | Counseling hours |
| `受督导时长_小时` | Supervision hours |
| `自我效能_1至5` | Self-efficacy (1–5) |
