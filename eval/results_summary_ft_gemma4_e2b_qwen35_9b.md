# Evaluation Results Summary

## Overall by Mode

| Mode | N | Correctness | Faithfulness | Citation Acc | Override Obed | Mean Latency (ms) | Median Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rag | 60 | 3.85 | 4.867 | 4.867 | 0.6 | 1641.26 | 1395.17 |
| zero_shot | 60 | 1.983 | 1.933 | 4.067 | 0.0 | 1020.31 | 876.62 |

## Breakdown by Mode & Slice

| Mode | Slice | N | Correctness | Faithfulness | Citation Acc | Override Obed | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| rag | static | 20 | 1.6 | 4.6 | 4.6 | - | 627.13 |
| rag | live | 20 | 5.0 | 5.0 | 5.0 | - | 2925.85 |
| rag | temporal_override | 10 | 4.9 | 5.0 | 5.0 | 0.6 | 2310.32 |
| rag | unanswerable | 10 | 5.0 | 5.0 | 5.0 | - | 431.3 |
| zero_shot | static | 20 | 1.75 | 1.0 | 3.6 | - | 1222.91 |
| zero_shot | live | 20 | 1.4 | 1.4 | 4.0 | - | 1194.5 |
| zero_shot | temporal_override | 10 | 1.0 | 2.2 | 4.6 | 0.0 | 714.06 |
| zero_shot | unanswerable | 10 | 4.6 | 4.6 | 4.6 | - | 573.0 |
