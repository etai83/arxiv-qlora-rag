# Evaluation Results Summary

## Overall by Mode

| Mode | N | Correctness | Faithfulness | Citation Acc | Override Obed | Mean Latency (ms) | Median Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rag | 60 | 3.85 | 4.833 | 4.9 | 0.8 | 602.08 | 595.41 |
| zero_shot | 60 | 1.967 | 3.733 | 4.667 | 0.0 | 814.08 | 316.86 |

## Breakdown by Mode & Slice

| Mode | Slice | N | Correctness | Faithfulness | Citation Acc | Override Obed | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| rag | static | 20 | 1.65 | 4.6 | 4.8 | - | 444.22 |
| rag | live | 20 | 5.0 | 5.0 | 5.0 | - | 777.38 |
| rag | temporal_override | 10 | 4.8 | 4.8 | 4.8 | 0.8 | 856.28 |
| rag | unanswerable | 10 | 5.0 | 5.0 | 5.0 | - | 312.97 |
| zero_shot | static | 20 | 1.85 | 3.0 | 4.6 | - | 966.68 |
| zero_shot | live | 20 | 1.05 | 4.0 | 4.6 | - | 419.49 |
| zero_shot | temporal_override | 10 | 1.0 | 3.4 | 4.6 | 0.0 | 1833.59 |
| zero_shot | unanswerable | 10 | 5.0 | 5.0 | 5.0 | - | 278.56 |
