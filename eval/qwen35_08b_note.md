# Did QLoRA help `qwen3.5:0.8b-mlx`?

Judge is `qwen3.5:9b` only, on the same 60-prompt golden set (N=120 scored rows). Side-by-side scores are in `eval/model_comparison_qwen35_08b.md`. Training config is `data/qlora_qwen35_08b/lora_config.yaml`.

Fine-tuning helped. Pooled correctness moved from 2.375 to 2.700 (+0.325, 95% CI [+0.083, +0.575]). That interval excludes zero. The gain is zero-shot only: 1.217 to 1.867 (+0.650). RAG stayed at 3.533 (delta 0.000, CI [-0.333, +0.333]). 24 prompts improved, 87 tied, and 9 regressed (net +15). The largest zero-shot slice gain is unanswerable, 1.8 to 3.8, where the fine-tuned model abstains more often (3/10 to 7/10).

The earlier `llama3.2:3b` run under the same judge moved less and was not significant: pooled 2.692 to 2.825 (+0.133, CI [-0.092, +0.358]), zero-shot 1.733 to 1.867 (+0.134), RAG 3.650 to 3.783 (+0.133). After fine-tuning, the 0.8b zero-shot score matches the fine-tuned 3B score (both 1.867). Its pooled score (2.700) sits just above the 3B base (2.692) and below the fine-tuned 3B (2.825), because RAG did not move and remains below the 3B RAG scores.

## Setup that differs from the 3B run

Same rows (`data/qlora` copied to `data/qlora_qwen35_08b`), rank 16, scale 2.0, dropout 0.05, 600 iterations, all 24 text layers, learning rate 1e-4, max sequence 2048, seed 42. Batch size is 1, not 4. Batch size 4 OOMs on this Mac Mini: Qwen3.5 training uses the differentiable GatedDeltaNet path, and a batch of 4 at this length exceeds the Metal buffer limit (about 28 GB). Wall time was 4430.95 s. Validation loss went from 1.526 to a best of 0.681 at iteration 350. Checkpoints are saved every 200 steps, so the fused adapter is iteration 600 (val 0.715), the best saved checkpoint. The served model is `qwen3.5-qlora:0.8b`.
