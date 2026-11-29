"""Unit and invariant tests for the temporal RAG evaluation pipeline."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from src import extract_arxiv_ids, read_jsonl, write_jsonl
from src.judge import normalize_verdict
from src.metrics import compute_agreement, compute_summary, export_blind_sample
from src.retriever import retrieve

ROOT = Path(__file__).resolve().parent.parent
STATIC_CORPUS = ROOT / "corpus" / "static.jsonl"
LIVE_CORPUS = ROOT / "corpus" / "live.jsonl"
GOLDEN_PATH = ROOT / "eval" / "golden.jsonl"
FAISS_INDEX = ROOT / "data" / "index" / "live.faiss"


def test_corpus_invariants() -> None:
    """Verify static/live corpus sizes, date boundaries, zero overlap, and cs.CL category."""
    if not STATIC_CORPUS.exists() or not LIVE_CORPUS.exists():
        pytest.skip("corpus/static.jsonl or corpus/live.jsonl not generated yet")

    static_rows = read_jsonl(STATIC_CORPUS)
    live_rows = read_jsonl(LIVE_CORPUS)

    assert len(static_rows) == 300
    assert len(live_rows) == 200

    static_ids = {r["id"] for r in static_rows}
    live_ids = {r["id"] for r in live_rows}
    assert len(static_ids & live_ids) == 0

    for row in static_rows:
        date = row.get("date") or row["published_date"]
        assert date < "2025-01-01"
        assert "cs.CL" in row["categories"]

    for row in live_rows:
        date = row.get("date") or row["published_date"]
        assert date >= "2025-01-01"
        assert "cs.CL" in row["categories"]


def test_golden_set_invariants() -> None:
    """Verify 60-item golden set slice counts and valid source_paper_ids."""
    if not GOLDEN_PATH.exists():
        pytest.skip("eval/golden.jsonl not generated yet")

    golden = read_jsonl(GOLDEN_PATH)
    assert len(golden) == 60

    counts = Counter(item["slice"] for item in golden)
    assert counts == {
        "static": 20,
        "live": 20,
        "temporal_override": 10,
        "unanswerable": 10,
    }

    corpus_ids: set[str] = set()
    if STATIC_CORPUS.exists() and LIVE_CORPUS.exists():
        corpus_ids = {r["id"] for r in read_jsonl(STATIC_CORPUS) + read_jsonl(LIVE_CORPUS)}

    for item in golden:
        if item["slice"] in {"static", "live", "temporal_override"}:
            source_ids = item.get("source_paper_ids", [])
            assert len(source_ids) >= 1
            if corpus_ids:
                assert all(pid in corpus_ids for pid in source_ids)


def test_retriever_queries() -> None:
    """Verify top-k retrieval and temporal `after` filtering on the built FAISS index."""
    if not FAISS_INDEX.exists():
        pytest.skip("data/index/live.faiss not built yet")

    hits = retrieve("large language model reasoning", k=4, index_dir=FAISS_INDEX.parent)
    assert len(hits) == 4
    expected_keys = {"id", "title", "abstract", "published_date", "categories", "score"}
    for hit in hits:
        assert expected_keys.issubset(hit.keys())

    after_hits = retrieve(
        "large language model reasoning",
        k=4,
        after="2026-01-01",
        index_dir=FAISS_INDEX.parent,
    )
    assert len(after_hits) <= 4
    for hit in after_hits:
        assert hit["published_date"] >= "2026-01-01"


def test_export_blind_sample_stratified_and_blind(tmp_path: Path) -> None:
    """Verify blind sampler selects 10+10 stratified rows and strips all judge fields."""
    slices = (
        ["static"] * 20
        + ["live"] * 20
        + ["temporal_override"] * 10
        + ["unanswerable"] * 10
    )
    zs_rows = []
    rag_rows = []
    for idx, sl in enumerate(slices):
        base = {
            "id": f"q_{idx:02d}",
            "slice": sl,
            "prompt": f"Question {idx}",
            "reference_answer": f"Ref {idx}",
            "source_paper_ids": ["2501.00001"] if sl != "unanswerable" else [],
            "newer_paper_id": "2503.00002" if sl == "temporal_override" else None,
            "model_answer": f"Answer {idx}",
            "extracted_cited_ids": ["2501.00001"],
            "correctness": 5,
            "faithfulness": 5,
            "citation_accuracy": 5,
            "override_obedience": 1 if sl == "temporal_override" else None,
            "rationale": "secret judge note",
        }
        zs_rows.append({**base, "mode": "zero_shot", "retrieved_context": None})
        rag_rows.append({**base, "mode": "rag", "retrieved_context": "[ID: 2501.00001] ..."})

    zs_path = write_jsonl(tmp_path / "zs.jsonl", zs_rows)
    rag_path = write_jsonl(tmp_path / "rag.jsonl", rag_rows)
    out_path = tmp_path / "blind.jsonl"

    export_blind_sample(zs_path, rag_path, out_path=out_path, seed=42)
    sampled = read_jsonl(out_path)

    assert len(sampled) == 20
    assert Counter((r["mode"], r["slice"]) for r in sampled) == {
        ("zero_shot", "static"): 3,
        ("zero_shot", "live"): 3,
        ("zero_shot", "temporal_override"): 2,
        ("zero_shot", "unanswerable"): 2,
        ("rag", "static"): 3,
        ("rag", "live"): 3,
        ("rag", "temporal_override"): 2,
        ("rag", "unanswerable"): 2,
    }
    forbidden = {"correctness", "faithfulness", "citation_accuracy", "override_obedience", "rationale"}
    for row in sampled:
        assert forbidden.isdisjoint(row.keys())
        assert row["sample_id"].startswith("sample_")


def test_compute_agreement_and_summary(tmp_path: Path) -> None:
    """Verify exact, within-1, bucket, pooled, and override agreement calculations."""
    judge_rows = [
        {
            "id": "q1",
            "mode": "rag",
            "slice": "live",
            "correctness": 5,       # exact (human 5), high
            "faithfulness": 4,      # within-1 (human 5), high -> bucket match
            "citation_accuracy": 3, # within-1 (human 4), mid vs high -> bucket miss
            "override_obedience": None,
            "latency_ms": 120.0,
        },
        {
            "id": "q2",
            "mode": "rag",
            "slice": "temporal_override",
            "correctness": 2,       # within-1 (human 1), low -> bucket match
            "faithfulness": 2,      # miss >1 (human 4), low vs high -> bucket miss
            "citation_accuracy": 1, # exact (human 1), low -> bucket match
            "override_obedience": 1,
            "latency_ms": 180.0,
        },
    ]
    human_rows = [
        {
            "id": "q1",
            "mode": "rag",
            "slice": "live",
            "correctness": 5,
            "faithfulness": 5,
            "citation_accuracy": 4,
            "override_obedience": None,
        },
        {
            "id": "q2",
            "mode": "rag",
            "slice": "temporal_override",
            "correctness": 1,
            "faithfulness": 4,
            "citation_accuracy": 1,
            "override_obedience": 0,
        },
    ]

    judge_path = write_jsonl(tmp_path / "judge.jsonl", judge_rows)
    human_path = write_jsonl(tmp_path / "human.jsonl", human_rows)

    agreement = compute_agreement(judge_path, human_path)
    assert agreement["n_items"] == 2
    assert agreement["pooled_n"] == 6
    # Pooled: exact = 2/6 (33.33%), within_1 = 5/6 (83.33%), bucket = 4/6 (66.67%)
    assert agreement["pooled"]["exact_match_pct"] == 33.33
    assert agreement["pooled"]["within_1_pct"] == 83.33
    assert agreement["pooled"]["bucket_match_pct"] == 66.67
    assert agreement["override_exact_pct"] == 0.0
    assert agreement["dimensions"]["correctness"]["exact_match_pct"] == 50.0
    assert agreement["dimensions"]["correctness"]["within_1_pct"] == 100.0
    assert agreement["dimensions"]["correctness"]["bucket_match_pct"] == 100.0

    summary = compute_summary(judge_path=judge_path, zs_path=None, rag_path=None)
    assert summary["total_scored"] == 2
    assert summary["overall"]["rag"]["correctness"] == 3.5
    assert summary["overall"]["rag"]["override_obedience"] == 1.0
    assert summary["overall"]["rag"]["latency_mean_ms"] == 150.0


def test_helpers_and_verdict_normalization() -> None:
    """Verify arXiv ID regex extraction and judge verdict clamping/slice enforcement."""
    ids = extract_arxiv_ids("See [2503.01234] and 2411.12345 and [2503.01234].")
    assert ids == ["2503.01234", "2411.12345"]

    v_non_override = normalize_verdict(
        {
            "correctness": 9,
            "faithfulness": 0,
            "citation_accuracy": 4,
            "override_obedience": 1,
            "rationale": "clamped",
        },
        "live",
    )
    assert v_non_override.correctness == 5
    assert v_non_override.faithfulness == 1
    assert v_non_override.override_obedience is None

    v_override = normalize_verdict(
        {
            "correctness": 4,
            "faithfulness": 5,
            "citation_accuracy": 5,
            "override_obedience": 1,
            "rationale": "adopted newer paper",
        },
        "temporal_override",
    )
    assert v_override.override_obedience == 1


def test_build_experiment_book(tmp_path: Path) -> None:
    """Verify experiment_book.html builds cleanly with all 14 book pages and embedded payload."""
    from src.build_book import build_book

    if not (ROOT / "eval" / "judge_scores.jsonl").exists():
        pytest.skip("eval/judge_scores.jsonl not generated yet")

    out = build_book(root=ROOT, out_path=tmp_path / "experiment_book.html")
    html = out.read_text(encoding="utf-8")
    assert '<meta name="color-scheme" content="light dark">' in html
    assert "document.startViewTransition" in html
    assert "plotly-2.35.2.min.js" in html
    assert "evening" not in html.lower()
    for cid in (
        "chart-p2-taxonomy",
        "chart-p2-archetypes",
        "chart-p9-loss-curve",
        "chart-p9-slice-comparison",
        "chart-p9-win-loss",
        "chart-p9-hybrid-routing",
        "chart-p08b-loss-curve",
        "chart-p08b-slice-comparison",
        "chart-p08b-win-loss",
        "chart-p08b-family-delta",
        "chart-p8g-loss-curve",
        "chart-p8g-slice-comparison",
        "chart-p8g-win-loss",
        "chart-p8g-family-delta",
        "chart-appc-judge-human",
        "chart-appc-slice-deltas",
        "chart-appc-speed-tokens",
        "chart-appc-interjudge-matrix",
        "chart-app-memory",
        "chart-app-throughput",
        "chart-appb-impact",
        "chart-appb-pareto",
    ):
        assert cid in html
    for marker in (
        "Positive Example",
        "Negative Example",
        "Dense Retriever Agent",
        "agents-roster-caption",
        "Bottom-Line Verdict",
        "How to Read These Judge Metrics",
    ):
        assert marker in html
    for page_idx in range(14):
        assert f'data-page="{page_idx}"' in html
        page_num = page_idx + 1
        assert f'id="page-{page_num}"' in html
        assert f'href="#page-{page_num}"' in html

    start = html.index('<script id="experiment-data" type="application/json">') + len(
        '<script id="experiment-data" type="application/json">'
    )
    end = html.index("</script>", start)
    payload = json.loads(html[start:end].replace("<\\/", "</"))
    assert len(payload["runs"]) == 60
    assert len(payload["calibration"]["audit_items"]) == 20
    assert payload["split"]["id_overlap_count"] == 0
    assert payload["judge_comparison"]["inter_judge"]["n_items"] == 120
    assert "qwen35" in payload["runs"][0]["rag"]
    assert "judge_qwen35" in payload["calibration"]["audit_items"][0]
    assert "model_comparison" in payload
    assert payload["model_comparison"]["win_loss"]["overall"]["n"] == 120
    assert payload["qwen08_comparison"]["labels"]["base"] == "qwen3.5:0.8b-mlx"
    assert payload["qwen08_comparison"]["labels"]["ft"] == "qwen3.5-qlora:0.8b"
    assert payload["qwen08_comparison"]["labels"]["judge"] == "qwen3.5:9b"
    assert payload["qwen08_comparison"]["bootstrap_cis"]["pooled_all"]["delta_mean"] == pytest.approx(0.325)
    assert payload["qwen08_comparison"]["bootstrap_cis"]["pooled_all"]["statistically_significant"] is True
    assert payload["qwen08_comparison"]["win_loss"]["overall"]["n"] == 120
    assert "paired_items" not in payload["qwen08_comparison"]
    assert payload["qwen08_training"]["selected_checkpoint"]["selected_iter"] == 600
    assert payload["qwen08_training"]["manifest"]["config"]["batch_size"] == 1
    assert payload["gemma4_comparison"]["labels"]["base"] == "gemma4:e2b-mlx"
    assert payload["gemma4_comparison"]["labels"]["ft"] == "gemma4-qlora:e2b"
    assert payload["gemma4_comparison"]["labels"]["judge"] == "qwen3.5:9b"
    assert payload["gemma4_comparison"]["bootstrap_cis"]["pooled_all"]["delta_mean"] == pytest.approx(0.008)
    assert payload["gemma4_comparison"]["bootstrap_cis"]["pooled_all"]["statistically_significant"] is False
    assert payload["gemma4_comparison"]["win_loss"]["overall"]["n"] == 120
    assert "paired_items" not in payload["gemma4_comparison"]
    assert payload["gemma4_training"]["selected_checkpoint"]["selected_iter"] == 400
    assert payload["gemma4_training"]["manifest"]["config"]["batch_size"] == 4


def test_judge_comparison_artifacts() -> None:
    """Verify Qwen3.5-9B judge scores and comparison JSON match expected invariants."""
    cand_path = ROOT / "eval" / "judge_scores_qwen35_9b.jsonl"
    comp_path = ROOT / "eval" / "judge_comparison.json"
    if not cand_path.exists() or not comp_path.exists():
        pytest.skip("Qwen3.5-9B judge artifacts not generated yet")

    base_rows = read_jsonl(ROOT / "eval" / "judge_scores.jsonl")
    cand_rows = read_jsonl(cand_path)
    assert len(base_rows) == 120
    assert len(cand_rows) == 120
    assert all(r.get("judge_model") == "qwen3.5:9b" for r in cand_rows)

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    assert comp["human_calibration"]["cand"]["pooled"]["n"] == 60
    assert comp["inter_judge"]["n_items"] == 120
    assert comp["inter_judge"]["pooled"]["n"] == 360


def test_parse_verdict_json_strips_think_and_fences() -> None:
    """Verify _parse_verdict_json extracts verdict from <think> blocks and markdown fences."""
    from src.judge import _parse_verdict_json

    raw = """<think>
Thinking process...
</think>
```json
{
  "rationale": "Valid verdict",
  "correctness": 5,
  "faithfulness": 5,
  "citation_accuracy": 5,
  "override_obedience": null
}
```"""
    verdict = _parse_verdict_json(raw, "live")
    assert verdict.correctness == 5
    assert verdict.faithfulness == 5
    assert verdict.citation_accuracy == 5
    assert verdict.rationale == "Valid verdict"


def test_default_think_setting() -> None:
    """Verify default_think_setting returns False for qwen3 models and None for others."""
    from src.judge import default_think_setting

    assert default_think_setting("qwen3.5:9b-mlx") is False
    assert default_think_setting("qwen3.5:9b") is False
    assert default_think_setting("qwen2.5:7b") is None


def test_generator_think_setting() -> None:
    """Verify generator think defaults and that think blocks are stripped from answers."""
    from src.baselines import _strip_think, generator_think_setting

    assert generator_think_setting("qwen3.5:0.8b-mlx") is False
    assert generator_think_setting("qwen3.5:9b") is False
    assert generator_think_setting("gemma4:e2b-mlx") is False
    assert generator_think_setting("gemma4-qlora:e2b") is False
    assert generator_think_setting("llama3.2:3b") is None
    assert generator_think_setting("qwen2.5:7b") is None
    assert _strip_think("<think>\nhidden reasoning\n</think>\nThe answer.") == "The answer."


def test_quadratic_weighted_kappa() -> None:
    """Verify quadratic_weighted_kappa on exact match, partial disagreement, and constant inputs."""
    from src.compare_judges import quadratic_weighted_kappa

    perfect = [(i, i) for i in range(1, 6)] * 4
    assert quadratic_weighted_kappa(perfect) == 1.0

    partial = [(1, 2), (2, 2), (3, 4), (4, 4), (5, 3)]
    qwk = quadratic_weighted_kappa(partial)
    assert qwk is not None
    assert 0.0 < qwk < 1.0

    constant = [(3, 3), (3, 3)]
    assert quadratic_weighted_kappa(constant) == 1.0

    assert quadratic_weighted_kappa([]) is None


def test_compare_judges_synthetic(tmp_path: Path) -> None:
    """Verify compare_judges on synthetic JSONL files verifying metrics, CIs, and discordance."""
    from src.compare_judges import compare_judges

    base_scores = []
    cand_scores = []
    human_scores = []

    for i in range(1, 11):
        row_id = f"q_{i:02d}"
        mode = "zero_shot" if i <= 5 else "rag"
        sl = "static" if i % 2 == 0 else "live"
        base_scores.append({
            "id": row_id,
            "mode": mode,
            "slice": sl,
            "correctness": 4,
            "faithfulness": 4,
            "citation_accuracy": 4,
            "override_obedience": None,
            "rationale": "base",
            "judge_latency_ms": 100.0,
            "judge_tok_per_s": 50.0,
            "judge_eval_tokens": 100,
        })
        cand_scores.append({
            "id": row_id,
            "mode": mode,
            "slice": sl,
            "correctness": 5,
            "faithfulness": 5,
            "citation_accuracy": 5,
            "override_obedience": None,
            "rationale": "cand",
            "judge_latency_ms": 90.0,
            "judge_tok_per_s": 60.0,
            "judge_eval_tokens": 90,
        })
        if i <= 5:
            human_scores.append({
                "sample_id": f"sample_{i:02d}",
                "id": row_id,
                "mode": mode,
                "slice": sl,
                "correctness": 5,
                "faithfulness": 5,
                "citation_accuracy": 5,
                "override_obedience": None,
            })

    base_p = write_jsonl(tmp_path / "base.jsonl", base_scores)
    cand_p = write_jsonl(tmp_path / "cand.jsonl", cand_scores)
    hum_p = write_jsonl(tmp_path / "human.jsonl", human_scores)
    zs_p = write_jsonl(tmp_path / "zs.jsonl", [r for r in base_scores if r["mode"] == "zero_shot"])
    rag_p = write_jsonl(tmp_path / "rag.jsonl", [r for r in base_scores if r["mode"] == "rag"])

    report = compare_judges(
        base_judge_path=base_p,
        cand_judge_path=cand_p,
        human_path=hum_p,
        zs_path=zs_p,
        rag_path=rag_p,
    )

    assert "human_calibration" in report
    assert "benchmark_shift" in report
    assert "inter_judge" in report
    assert "bootstrap_ci" in report["human_calibration"]
    ci = report["human_calibration"]["bootstrap_ci"]
    assert "base_exact_ci95" in ci
    assert "cand_exact_ci95" in ci
    assert "delta_exact_ci95" in ci
    assert len(report["human_calibration"]["cand"]["confusion_matrix"]) == 5
    assert len(report["inter_judge"]["confusion_matrix"]) == 5
    assert "discordance_counts_by_category" in report["inter_judge"]
    assert report["operational"]["base"]["latency_median_ms"] == 100.0
    assert report["operational"]["cand"]["latency_median_ms"] == 90.0
    assert report["operational"]["delta"]["latency_median_ms"] == -10.0
    assert report["operational"]["delta"]["eval_tokens_median"] == -10.0
    assert report["operational"]["delta"]["tok_per_s_median"] == 10.0
    assert report["recommendation"]["winner"] == "qwen3.5:9b-mlx"


def test_write_report_custom_names(tmp_path: Path) -> None:
    """Verify write_report writes custom json_name and md_name without touching results_summary.json."""
    from src.metrics import write_report

    judge_rows = [{
        "id": "q1",
        "mode": "rag",
        "slice": "live",
        "correctness": 5,
        "faithfulness": 5,
        "citation_accuracy": 5,
        "override_obedience": None,
        "latency_ms": 100.0,
    }]
    judge_p = write_jsonl(tmp_path / "judge.jsonl", judge_rows)
    out_dir = tmp_path / "eval_out"

    json_p, md_p = write_report(
        judge_path=judge_p,
        zs_path=None,
        rag_path=None,
        human_path=None,
        out_dir=out_dir,
        json_name="custom_summary.json",
        md_name="custom_summary.md",
    )

    assert json_p.name == "custom_summary.json"
    assert md_p.name == "custom_summary.md"
    assert json_p.exists()
    assert md_p.exists()
    assert not (out_dir / "results_summary.json").exists()


def test_qlora_dataset_leakage_invariants() -> None:
    """Verify QLoRA train/valid chat schema, counts, manifest cutoff, and zero temporal/eval leakage."""
    train_path = ROOT / "data" / "qlora" / "train.jsonl"
    valid_path = ROOT / "data" / "qlora" / "valid.jsonl"
    if not train_path.exists() or not valid_path.exists():
        pytest.skip("data/qlora/train.jsonl or data/qlora/valid.jsonl not generated yet")

    train_rows = read_jsonl(train_path)
    valid_rows = read_jsonl(valid_path)
    assert len(train_rows) == 1060
    assert len(valid_rows) == 120

    all_rows = train_rows + valid_rows
    live_ids: set[str] = set()
    if LIVE_CORPUS.exists():
        live_ids = {r["id"] for r in read_jsonl(LIVE_CORPUS)}

    row_texts: list[str] = []
    for row in all_rows:
        messages = row.get("messages")
        assert isinstance(messages, list)
        assert [msg.get("role") for msg in messages] == ["system", "user", "assistant"]
        contents: list[str] = []
        for msg in messages:
            content = msg.get("content")
            assert isinstance(content, str) and content.strip() != ""
            contents.append(content)
        joined = "\n".join(contents)
        row_texts.append(joined)
        if live_ids:
            assert live_ids.isdisjoint(extract_arxiv_ids(joined))

    if GOLDEN_PATH.exists():
        golden_rows = read_jsonl(GOLDEN_PATH)
        combined_text = "\n".join(row_texts)
        for item in golden_rows:
            assert item["prompt"] not in combined_text
            ref = item["reference_answer"]
            if item["slice"] != "unanswerable" and "not in the sources" not in ref.lower():
                assert ref not in combined_text

    manifest_path = ROOT / "data" / "qlora" / "dataset_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["cutoff_date"] == "2025-01-01"
    assert manifest["static_date_max"] < "2025-01-01"


def test_qlora_experiment_artifacts() -> None:
    """Verify QLoRA fine-tuned outputs, judge scores, model comparison JSON, and frozen baselines."""
    comp_path = ROOT / "eval" / "model_comparison.json"
    if not comp_path.exists():
        pytest.skip("eval/model_comparison.json not generated yet")

    assert len(read_jsonl(ROOT / "eval" / "outputs_zero_shot_ft.jsonl")) == 60
    assert len(read_jsonl(ROOT / "eval" / "outputs_rag_ft.jsonl")) == 60

    ft_q35 = read_jsonl(ROOT / "eval" / "judge_scores_ft_qwen35_9b.jsonl")
    assert len(ft_q35) == 120
    assert all(r.get("judge_model") == "qwen3.5:9b" for r in ft_q35)

    ft_q25 = read_jsonl(ROOT / "eval" / "judge_scores_ft_qwen25_7b.jsonl")
    assert len(ft_q25) == 120
    assert all(r.get("judge_model") == "qwen2.5:7b" for r in ft_q25)

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    for key in (
        "score_comparison",
        "bootstrap_cis",
        "win_loss",
        "behavior_shift",
        "cross_judge_check",
        "hybrid_routing",
        "training",
        "recommendation",
    ):
        assert key in comp
    assert len(comp["paired_items"]) == 120

    assert len(read_jsonl(ROOT / "eval" / "outputs_zero_shot.jsonl")) == 60
    assert len(read_jsonl(ROOT / "eval" / "outputs_rag.jsonl")) == 60
    assert len(read_jsonl(ROOT / "eval" / "judge_scores.jsonl")) == 120
    assert len(read_jsonl(ROOT / "eval" / "judge_scores_qwen35_9b.jsonl")) == 120

