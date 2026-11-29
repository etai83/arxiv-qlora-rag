# Evaluation Results Summary

## Overall by Mode

| Mode | N | Correctness | Faithfulness | Citation Acc | Override Obed | Mean Latency (ms) | Median Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rag | 60 | 3.533 | 4.833 | 4.95 | 0.3 | 664.31 | 438.44 |
| zero_shot | 60 | 1.867 | 2.0 | 3.6 | 0.0 | 607.15 | 415.75 |

## Breakdown by Mode & Slice

| Mode | Slice | N | Correctness | Faithfulness | Citation Acc | Override Obed | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| rag | static | 20 | 1.8 | 4.8 | 5.0 | - | 297.54 |
| rag | live | 20 | 4.7 | 5.0 | 5.0 | - | 1184.78 |
| rag | temporal_override | 10 | 3.2 | 4.4 | 4.7 | 0.3 | 726.89 |
| rag | unanswerable | 10 | 5.0 | 5.0 | 5.0 | - | 294.3 |
| zero_shot | static | 20 | 1.75 | 1.4 | 4.0 | - | 621.07 |
| zero_shot | live | 20 | 1.25 | 1.0 | 2.6 | - | 698.6 |
| zero_shot | temporal_override | 10 | 1.4 | 3.0 | 3.8 | 0.0 | 339.71 |
| zero_shot | unanswerable | 10 | 3.8 | 4.2 | 4.6 | - | 663.88 |
