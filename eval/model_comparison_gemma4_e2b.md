# Model Comparison Report: `gemma4:e2b-mlx` vs `gemma4-qlora:e2b`

- **Base Model**: `gemma4:e2b-mlx`
- **Fine-Tuned Model**: `gemma4-qlora:e2b`
- **Primary Judge**: `qwen3.5:9b`

## Executive Recommendation

RECOMMEND `gemma4-qlora:e2b` over `gemma4:e2b-mlx` (qwen3.5:9b): pooled correctness +0.008 (95% CI [-0.192, +0.208], not statistically significant; zero-shot +0.017, RAG +0.0).

- Pooled correctness (N=120): 2.908 -> 2.917 (delta +0.008, 95% CI [-0.192, +0.208], not statistically significant).
- Zero-Shot correctness (N=60): 1.967 -> 1.983 (delta +0.017, 95% CI [-0.283, +0.283]).
- RAG correctness (N=60): 3.85 -> 3.85 (delta +0.0, 95% CI [-0.267, +0.267]).
- Prompt-level outcomes (N=120): 15 improved, 97 tied, 8 regressed (net wins +7).
- RAG behavior shift: abstentions 25 -> 26 (+1), spurious trailing abstentions 0 -> 0 (+0).
- Post-hoc hybrid simulation (tau=0.68, N=60): Base Hybrid 3.85 -> QLoRA Hybrid 3.85 (delta +0.0).

## 1. Score Comparison & Deltas

### Overall by Mode & Pooled
| Bucket | N | gemma4:e2b-mlx Corr | gemma4-qlora:e2b Corr | Delta Corr | Delta Faith | Delta Cite | Delta Ov. Obed | Delta Mean Lat (ms) | Delta Med Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot` | 60 | 1.967 | 1.983 | +0.016 | -1.8 | -0.6 | +0.0 | +206.23 | +559.76 |
| `rag` | 60 | 3.85 | 3.85 | +0.0 | +0.034 | -0.033 | -0.2 | +1039.18 | +799.76 |
| `pooled_all` | 120 | 2.908 | 2.917 | +0.009 | -0.883 | -0.316 | -0.1 | +622.71 | +572.36 |

### Breakdown by Mode & Slice
| Mode | Slice | N | gemma4:e2b-mlx Corr | gemma4-qlora:e2b Corr | Delta Corr | Delta Faith | Delta Cite | Delta Ov. Obed | Delta Mean Lat (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot` | `static` | 20 | 1.85 | 1.75 | -0.1 | -2.0 | -1.0 | - | +256.23 |
| `zero_shot` | `live` | 20 | 1.05 | 1.4 | +0.35 | -2.6 | -0.6 | - | +775.01 |
| `zero_shot` | `temporal_override` | 10 | 1.0 | 1.0 | +0.0 | -1.2 | +0.0 | +0.0 | -1119.53 |
| `zero_shot` | `unanswerable` | 10 | 5.0 | 4.6 | -0.4 | -0.4 | -0.4 | - | +294.44 |
| `rag` | `static` | 20 | 1.65 | 1.6 | -0.05 | +0.0 | -0.2 | - | +182.91 |
| `rag` | `live` | 20 | 5.0 | 5.0 | +0.0 | +0.0 | +0.0 | - | +2148.47 |
| `rag` | `temporal_override` | 10 | 4.8 | 4.9 | +0.1 | +0.2 | +0.2 | -0.2 | +1454.04 |
| `rag` | `unanswerable` | 10 | 5.0 | 5.0 | +0.0 | +0.0 | +0.0 | - | +118.33 |

## 2. Paired Bootstrap 95% Confidence Intervals

| Bucket | N | Base Mean | FT Mean | Delta Mean | 95% CI | Significant |
|---|---:|---:|---:|---:|---|---|
| `pooled_all` | 120 | 2.908 | 2.917 | +0.008 | [-0.192, +0.208] | no |
| `zero_shot_all` | 60 | 1.967 | 1.983 | +0.017 | [-0.283, +0.283] | no |
| `rag_all` | 60 | 3.85 | 3.85 | +0.0 | [-0.267, +0.267] | no |
| `zero_shot_static` | 20 | 1.85 | 1.75 | -0.1 | [-0.85, +0.65] | no |
| `zero_shot_live` | 20 | 1.05 | 1.4 | +0.35 | [+0.15, +0.55] | YES |
| `zero_shot_temporal_override` | 10 | 1.0 | 1.0 | +0.0 | [+0.0, +0.0] | no |
| `zero_shot_unanswerable` | 10 | 5.0 | 4.6 | -0.4 | [-1.2, +0.0] | no |
| `rag_static` | 20 | 1.65 | 1.6 | -0.05 | [-0.8, +0.75] | no |
| `rag_live` | 20 | 5.0 | 5.0 | +0.0 | [+0.0, +0.0] | no |
| `rag_temporal_override` | 10 | 4.8 | 4.9 | +0.1 | [+0.0, +0.3] | no |
| `rag_unanswerable` | 10 | 5.0 | 5.0 | +0.0 | [+0.0, +0.0] | no |
| `rag_temporal_override_obedience` | 10 | 0.8 | 0.6 | -0.2 | [-0.5, +0.0] | no |

## 3. Prompt-Level Win / Tie / Loss Matrix

| Scope | N | Improved | Tied | Regressed | Net Wins |
|---|---:|---:|---:|---:|---:|
| **overall** | 120 | 15 | 97 | 8 | +7 |
| `zero_shot` | 60 | 12 | 43 | 5 | +7 |
| `zero_shot/static` | 20 | 5 | 11 | 4 | +1 |
| `zero_shot/live` | 20 | 7 | 13 | 0 | +7 |
| `zero_shot/temporal_override` | 10 | 0 | 10 | 0 | +0 |
| `zero_shot/unanswerable` | 10 | 0 | 9 | 1 | -1 |
| `rag` | 60 | 3 | 54 | 3 | +0 |
| `rag/static` | 20 | 2 | 15 | 3 | -1 |
| `rag/live` | 20 | 0 | 20 | 0 | +0 |
| `rag/temporal_override` | 10 | 1 | 9 | 0 | +1 |
| `rag/unanswerable` | 10 | 0 | 10 | 0 | +0 |

## 4. Behavioral Shift Analysis

| Mode | Slice | Base Abst | FT Abst | Base Cited | FT Cited | Base Uncited | FT Uncited | Base Spurious Trail | FT Spurious Trail |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot` | `static` | 8 | 0 | 0 | 0 | 12 | 20 | 0 | 0 |
| `zero_shot` | `live` | 13 | 0 | 0 | 0 | 7 | 20 | 0 | 0 |
| `zero_shot` | `temporal_override` | 1 | 0 | 0 | 0 | 9 | 10 | 0 | 0 |
| `zero_shot` | `unanswerable` | 9 | 9 | 0 | 0 | 1 | 1 | 0 | 0 |
| `rag` | `static` | 15 | 16 | 3 | 4 | 2 | 0 | 0 | 0 |
| `rag` | `live` | 0 | 0 | 20 | 20 | 0 | 0 | 0 | 0 |
| `rag` | `temporal_override` | 0 | 0 | 10 | 10 | 0 | 0 | 0 | 0 |
| `rag` | `unanswerable` | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 |

## 5. Dual-Judge Cross-Check

- Unavailable: Secondary judge score file(s) not found.

## 6. Post-Hoc Similarity-Gated Hybrid Routing Simulation

- Note: Post-hoc threshold routing over measured zero_shot and rag outputs

### Threshold Sweep (`tau`)
| tau | N | RAG Routed % | Base Hybrid Corr | QLoRA Hybrid Corr | Delta Corr |
|---:|---:|---:|---:|---:|---:|
| 0.55 | 60 | 100.0% | 3.85 | 3.85 | +0.0 |
| 0.60 | 60 | 100.0% | 3.85 | 3.85 | +0.0 |
| 0.65 | 60 | 96.67% | 3.85 | 3.85 | +0.0 |
| 0.68 | 60 | 93.33% | 3.85 | 3.85 | +0.0 |
| 0.70 | 60 | 86.67% | 3.9 | 3.833 | -0.067 |
| 0.75 | 60 | 68.33% | 3.783 | 3.817 | +0.034 |

### Default Threshold Slice Breakdown (`tau = 0.68`)
| Slice | N | RAG Routed % | Base Hybrid Corr | QLoRA Hybrid Corr | Delta Corr |
|---|---:|---:|---:|---:|---:|
| `static` | 20 | 95.0% | 1.65 | 1.6 | -0.05 |
| `live` | 20 | 100.0% | 5.0 | 5.0 | +0.0 |
| `temporal_override` | 10 | 100.0% | 4.8 | 4.9 | +0.1 |
| `unanswerable` | 10 | 70.0% | 5.0 | 5.0 | +0.0 |
| **overall** | 60 | 93.33% | 3.85 | 3.85 | +0.0 |

## 7. QLoRA Training Telemetry

### Training Manifest
- `config`: `{'model': 'mlx-community/gemma-4-e2b-it-4bit', 'train': True, 'fine_tune_type': 'lora', 'data': 'data/qlora_gemma4_e2b', 'seed': 42, 'num_layers': 35, 'batch_size': 4, 'iters': 600, 'val_batches': 25, 'learning_rate': 0.0001, 'steps_per_report': 10, 'steps_per_eval': 50, 'save_every': 200, 'adapter_path': 'models/gemma4_e2b_qlora_adapters', 'max_seq_length': 2048, 'grad_checkpoint': True, 'mask_prompt': True, 'lora_parameters': {'rank': 16, 'scale': 2.0, 'dropout': 0.05}, 'lr_schedule': {'name': 'cosine_decay', 'warmup': 40, 'arguments': [0.0001, 600, 1e-05]}}`
- `initial_train_loss`: `3.57`
- `best_train_loss`: `0.521`
- `final_train_loss`: `0.583`
- `initial_val_loss`: `3.562`
- `best_val_loss`: `0.707`
- `final_val_loss`: `0.836`
- `best_iter`: `500`
- `peak_mem_gb`: `None`
- `wall_time_s`: `5303.02`
- `adapter_size_mb`: `399.514`
- `trainable_params`: `{'percent': 0.565, 'trainable_millions': 26.165, 'total_millions': 4628.569}`

### Training Log Summary
- `n_entries`: `73`
- `max_step`: `600`
- `initial_loss`: `3.57`
- `final_loss`: `0.583`
- `min_loss`: `0.521`
- `final_val_loss`: `0.836`
- `min_val_loss`: `0.707`
