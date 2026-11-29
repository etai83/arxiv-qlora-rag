# Model Comparison Report: `qwen3.5:0.8b-mlx` vs `qwen3.5-qlora:0.8b`

- **Base Model**: `qwen3.5:0.8b-mlx`
- **Fine-Tuned Model**: `qwen3.5-qlora:0.8b`
- **Primary Judge**: `qwen3.5:9b`

## Executive Recommendation

RECOMMEND `qwen3.5-qlora:0.8b` over `qwen3.5:0.8b-mlx` (qwen3.5:9b): pooled correctness +0.325 (95% CI [+0.083, +0.575], statistically significant; zero-shot +0.65, RAG +0.0).

- Pooled correctness (N=120): 2.375 -> 2.7 (delta +0.325, 95% CI [+0.083, +0.575], statistically significant).
- Zero-Shot correctness (N=60): 1.217 -> 1.867 (delta +0.65, 95% CI [+0.317, +1.0]).
- RAG correctness (N=60): 3.533 -> 3.533 (delta +0.0, 95% CI [-0.333, +0.333]).
- Prompt-level outcomes (N=120): 24 improved, 87 tied, 9 regressed (net wins +15).
- RAG behavior shift: abstentions 35 -> 31 (-4), spurious trailing abstentions 0 -> 0 (+0).
- Post-hoc hybrid simulation (tau=0.68, N=60): Base Hybrid 3.467 -> QLoRA Hybrid 3.533 (delta +0.066).

## 1. Score Comparison & Deltas

### Overall by Mode & Pooled
| Bucket | N | qwen3.5:0.8b-mlx Corr | qwen3.5-qlora:0.8b Corr | Delta Corr | Delta Faith | Delta Cite | Delta Ov. Obed | Delta Mean Lat (ms) | Delta Med Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot` | 60 | 1.217 | 1.867 | +0.65 | +0.8 | +0.067 | +0.0 | -1172.45 | -1354.57 |
| `rag` | 60 | 3.533 | 3.533 | +0.0 | -0.05 | +0.033 | -0.1 | -137.55 | +141.48 |
| `pooled_all` | 120 | 2.375 | 2.7 | +0.325 | +0.375 | +0.05 | -0.05 | -655.0 | -857.39 |

### Breakdown by Mode & Slice
| Mode | Slice | N | qwen3.5:0.8b-mlx Corr | qwen3.5-qlora:0.8b Corr | Delta Corr | Delta Faith | Delta Cite | Delta Ov. Obed | Delta Mean Lat (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot` | `static` | 20 | 1.1 | 1.75 | +0.65 | +0.4 | +0.8 | - | -1211.86 |
| `zero_shot` | `live` | 20 | 1.15 | 1.25 | +0.1 | -0.2 | -1.6 | - | -1051.04 |
| `zero_shot` | `temporal_override` | 10 | 1.0 | 1.4 | +0.4 | +2.0 | -0.4 | +0.0 | -2049.22 |
| `zero_shot` | `unanswerable` | 10 | 1.8 | 3.8 | +2.0 | +2.4 | +2.4 | - | -459.63 |
| `rag` | `static` | 20 | 2.0 | 1.8 | -0.2 | +0.0 | +0.0 | - | +30.54 |
| `rag` | `live` | 20 | 4.8 | 4.7 | -0.1 | +0.0 | +0.15 | - | -206.37 |
| `rag` | `temporal_override` | 10 | 2.6 | 3.2 | +0.6 | -0.3 | -0.1 | -0.1 | -519.92 |
| `rag` | `unanswerable` | 10 | 5.0 | 5.0 | +0.0 | +0.0 | +0.0 | - | +46.22 |

## 2. Paired Bootstrap 95% Confidence Intervals

| Bucket | N | Base Mean | FT Mean | Delta Mean | 95% CI | Significant |
|---|---:|---:|---:|---:|---|---|
| `pooled_all` | 120 | 2.375 | 2.7 | +0.325 | [+0.083, +0.575] | YES |
| `zero_shot_all` | 60 | 1.217 | 1.867 | +0.65 | [+0.317, +1.0] | YES |
| `rag_all` | 60 | 3.533 | 3.533 | +0.0 | [-0.333, +0.333] | no |
| `zero_shot_static` | 20 | 1.1 | 1.75 | +0.65 | [+0.2, +1.2] | YES |
| `zero_shot_live` | 20 | 1.15 | 1.25 | +0.1 | [-0.15, +0.35] | no |
| `zero_shot_temporal_override` | 10 | 1.0 | 1.4 | +0.4 | [+0.0, +1.2] | no |
| `zero_shot_unanswerable` | 10 | 1.8 | 3.8 | +2.0 | [+0.8, +3.2] | YES |
| `rag_static` | 20 | 2.0 | 1.8 | -0.2 | [-0.8, +0.4] | no |
| `rag_live` | 20 | 4.8 | 4.7 | -0.1 | [-0.65, +0.5] | no |
| `rag_temporal_override` | 10 | 2.6 | 3.2 | +0.6 | [-0.1, +1.6] | no |
| `rag_unanswerable` | 10 | 5.0 | 5.0 | +0.0 | [+0.0, +0.0] | no |
| `rag_temporal_override_obedience` | 10 | 0.4 | 0.3 | -0.1 | [-0.5, +0.2] | no |

## 3. Prompt-Level Win / Tie / Loss Matrix

| Scope | N | Improved | Tied | Regressed | Net Wins |
|---|---:|---:|---:|---:|---:|
| **overall** | 120 | 24 | 87 | 9 | +15 |
| `zero_shot` | 60 | 19 | 38 | 3 | +16 |
| `zero_shot/static` | 20 | 9 | 10 | 1 | +8 |
| `zero_shot/live` | 20 | 4 | 14 | 2 | +2 |
| `zero_shot/temporal_override` | 10 | 1 | 9 | 0 | +1 |
| `zero_shot/unanswerable` | 10 | 5 | 5 | 0 | +5 |
| `rag` | 60 | 5 | 49 | 6 | -1 |
| `rag/static` | 20 | 1 | 17 | 2 | -1 |
| `rag/live` | 20 | 1 | 16 | 3 | -2 |
| `rag/temporal_override` | 10 | 3 | 6 | 1 | +2 |
| `rag/unanswerable` | 10 | 0 | 10 | 0 | +0 |

## 4. Behavioral Shift Analysis

| Mode | Slice | Base Abst | FT Abst | Base Cited | FT Cited | Base Uncited | FT Uncited | Base Spurious Trail | FT Spurious Trail |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot` | `static` | 0 | 0 | 1 | 0 | 19 | 20 | 0 | 0 |
| `zero_shot` | `live` | 0 | 0 | 0 | 0 | 20 | 20 | 0 | 0 |
| `zero_shot` | `temporal_override` | 0 | 1 | 0 | 0 | 10 | 9 | 0 | 0 |
| `zero_shot` | `unanswerable` | 3 | 7 | 0 | 0 | 7 | 3 | 0 | 0 |
| `rag` | `static` | 20 | 19 | 0 | 1 | 0 | 0 | 0 | 0 |
| `rag` | `live` | 0 | 0 | 8 | 20 | 12 | 0 | 0 | 0 |
| `rag` | `temporal_override` | 5 | 2 | 3 | 8 | 2 | 0 | 0 | 0 |
| `rag` | `unanswerable` | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 |

## 5. Dual-Judge Cross-Check

- Unavailable: Secondary judge score file(s) not found.

## 6. Post-Hoc Similarity-Gated Hybrid Routing Simulation

- Note: Post-hoc threshold routing over measured zero_shot and rag outputs

### Threshold Sweep (`tau`)
| tau | N | RAG Routed % | Base Hybrid Corr | QLoRA Hybrid Corr | Delta Corr |
|---:|---:|---:|---:|---:|---:|
| 0.55 | 60 | 100.0% | 3.533 | 3.533 | +0.0 |
| 0.60 | 60 | 100.0% | 3.533 | 3.533 | +0.0 |
| 0.65 | 60 | 96.67% | 3.533 | 3.533 | +0.0 |
| 0.68 | 60 | 93.33% | 3.467 | 3.533 | +0.066 |
| 0.70 | 60 | 86.67% | 3.4 | 3.583 | +0.183 |
| 0.75 | 60 | 68.33% | 3.083 | 3.4 | +0.317 |

### Default Threshold Slice Breakdown (`tau = 0.68`)
| Slice | N | RAG Routed % | Base Hybrid Corr | QLoRA Hybrid Corr | Delta Corr |
|---|---:|---:|---:|---:|---:|
| `static` | 20 | 95.0% | 2.0 | 1.8 | -0.2 |
| `live` | 20 | 100.0% | 4.8 | 4.7 | -0.1 |
| `temporal_override` | 10 | 100.0% | 2.6 | 3.2 | +0.6 |
| `unanswerable` | 10 | 70.0% | 4.6 | 5.0 | +0.4 |
| **overall** | 60 | 93.33% | 3.467 | 3.533 | +0.066 |

## 7. QLoRA Training Telemetry

### Training Manifest
- `config`: `{'model': 'mlx-community/Qwen3.5-0.8B-MLX-4bit', 'train': True, 'fine_tune_type': 'lora', 'data': 'data/qlora_qwen35_08b', 'seed': 42, 'num_layers': 24, 'batch_size': 1, 'iters': 600, 'val_batches': 25, 'learning_rate': 0.0001, 'steps_per_report': 10, 'steps_per_eval': 50, 'save_every': 200, 'adapter_path': 'models/qwen35_08b_qlora_adapters', 'max_seq_length': 2048, 'grad_checkpoint': True, 'mask_prompt': True, 'lora_parameters': {'rank': 16, 'scale': 2.0, 'dropout': 0.05}, 'lr_schedule': {'name': 'cosine_decay', 'warmup': 40, 'arguments': [0.0001, 600, 1e-05]}}`
- `initial_train_loss`: `1.474`
- `best_train_loss`: `0.489`
- `final_train_loss`: `1.086`
- `initial_val_loss`: `1.526`
- `best_val_loss`: `0.681`
- `final_val_loss`: `0.715`
- `best_iter`: `350`
- `peak_mem_gb`: `None`
- `wall_time_s`: `4430.95`
- `adapter_size_mb`: `165.321`
- `trainable_params`: `{'percent': 1.438, 'trainable_millions': 10.823, 'total_millions': 752.392}`

### Training Log Summary
- `n_entries`: `73`
- `max_step`: `600`
- `initial_loss`: `1.474`
- `final_loss`: `1.086`
- `min_loss`: `0.489`
- `final_val_loss`: `0.715`
- `min_val_loss`: `0.681`
