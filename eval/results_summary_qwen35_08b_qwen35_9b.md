# Evaluation Results Summary

## Overall by Mode

| Mode | N | Correctness | Faithfulness | Citation Acc | Override Obed | Mean Latency (ms) | Median Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rag | 60 | 3.533 | 4.883 | 4.917 | 0.4 | 801.86 | 296.96 |
| zero_shot | 60 | 1.217 | 1.2 | 3.533 | 0.0 | 1779.6 | 1770.32 |

## Breakdown by Mode & Slice

| Mode | Slice | N | Correctness | Faithfulness | Citation Acc | Override Obed | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| rag | static | 20 | 2.0 | 4.8 | 5.0 | - | 267.0 |
| rag | live | 20 | 4.8 | 5.0 | 4.85 | - | 1391.15 |
| rag | temporal_override | 10 | 2.6 | 4.7 | 4.8 | 0.4 | 1246.81 |
| rag | unanswerable | 10 | 5.0 | 5.0 | 5.0 | - | 248.08 |
| zero_shot | static | 20 | 1.1 | 1.0 | 3.2 | - | 1832.93 |
| zero_shot | live | 20 | 1.15 | 1.2 | 4.2 | - | 1749.64 |
| zero_shot | temporal_override | 10 | 1.0 | 1.0 | 4.2 | 0.0 | 2388.93 |
| zero_shot | unanswerable | 10 | 1.8 | 1.8 | 2.2 | - | 1123.51 |
