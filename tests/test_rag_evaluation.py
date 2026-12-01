import pytest
from types import SimpleNamespace

pytest.importorskip("ragas", reason="install requirements-rag-evaluation.txt for WP-RAGAS tests")

from app.rag.evaluation import (
    ContextPrecisionByChunkId,
    ContextRecallByChunkId,
    citation_metadata_valid,
    mrr_at_k,
    ndcg_at_k,
    precision_recall_at_k,
    validate_evidence_sources,
)
from app.rag.evidence_summary import summarize_evidence
from app.rag.models import Chunk, SearchHit
from scripts.rag_evaluate import _chunks_for_judge, _collect_candidate_pools, _ragas_metric_rows


def test_precision_recall_use_fixed_cutoff_and_verified_relevant_ids():
    assert precision_recall_at_k(["a", "b", "c", "d", "e"], ["b", "e", "z"], 5) == (0.4, 2 / 3)
    assert precision_recall_at_k(["a"], [], 5) == (None, None)


def test_mrr_and_ndcg_apply_requested_cutoffs():
    assert mrr_at_k(["x", "y", "a"], ["a"], 2) == 0.0
    assert mrr_at_k(["x", "a"], ["a"], 10) == 0.5
    assert ndcg_at_k(["x", "a"], ["a"], 2) == 1 / 1.584962500721156
    assert ndcg_at_k(["x"], [], 5) is None


def test_citation_metadata_checks_pdf_page_document_and_source(tmp_path):
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(b"%PDF-test")
    citation = {"document_id": "doc-a", "pdf_page": 2, "pdf_path": str(pdf), "title": "Title",
                "source": {"locator": "https://example.org/article"}}
    chunk = Chunk("chunk-a", "doc-a", "An exact sentence.", citation)
    assert citation_metadata_valid(chunk)
    invalid = Chunk("chunk-b", "doc-a", "text", {**citation, "pdf_page": 0})
    assert not citation_metadata_valid(invalid)
    wrong_document = Chunk("chunk-c", "doc-b", "text", citation)
    assert not citation_metadata_valid(wrong_document)


def test_evidence_span_validation_and_out_of_scope_abstention():
    citation = {"document_id": "doc-a", "pdf_page": 1, "pdf_path": "source.pdf", "title": "Title",
                "source": {"locator": "https://example.org/article"}}
    chunk = Chunk("chunk-a", "doc-a", "The report found 12 cases.", citation)
    hit = SearchHit(chunk, 1.0, "BM25")
    answer, sources = summarize_evidence("report cases count", [hit])
    assert answer
    assert validate_evidence_sources(sources, [hit]) == [
        {"chunk_id": "chunk-a", "exact_span_valid": True, "citation_consistent": True}
    ]
    answer, sources = summarize_evidence("current insulin dosing", [hit])
    assert answer == ""
    assert sources == ()


def test_pending_ground_truth_is_not_scored():
    question = {"review_status": "pending_review", "relevant_chunk_ids": ["chunk-a"]}
    relevant = question["relevant_chunk_ids"] if question["review_status"] == "verified" else []
    assert precision_recall_at_k(["chunk-a"], relevant, 5) == (None, None)
    assert mrr_at_k(["chunk-a"], relevant, 10) is None
    assert ndcg_at_k(["chunk-a"], relevant, 5) is None


def test_metric_helpers_are_deterministic():
    ranking = ["a", "b", "c", "d", "e"]
    relevant = ["b", "d"]
    expected = (precision_recall_at_k(ranking, relevant, 5), mrr_at_k(ranking, relevant),
                ndcg_at_k(ranking, relevant))
    for _ in range(10):
        assert (precision_recall_at_k(ranking, relevant, 5), mrr_at_k(ranking, relevant),
                ndcg_at_k(ranking, relevant)) == expected


def test_ragas_collection_metrics_use_reviewed_chunk_ids_without_a_judge():
    precision = ContextPrecisionByChunkId().score(
        retrieved_context_ids=["noise", "relevant-a", "noise-2", "relevant-b"],
        reference_context_ids=["relevant-a", "relevant-b"],
    )
    recall = ContextRecallByChunkId().score(
        retrieved_context_ids=["noise", "relevant-a", "noise-2", "relevant-b"],
        reference_context_ids=["relevant-a", "relevant-b", "missing"],
    )
    assert precision.value == 0.5
    assert recall.value == 2 / 3


def test_pipeline_marks_unverified_and_judge_metrics_as_na():
    rows = [{"mode": mode, "human_review_status": "pending_review", "relevant_chunk_ids": [],
             "retrieved_context_ids": ["chunk-a"]} for mode in ("BM25", "Dense", "Hybrid")]
    metrics = _ragas_metric_rows(rows)
    assert len(metrics) == 15
    assert all(item["status"] == "N/A" and item["value"] is None for item in metrics)
    assert all(item["reason"] for item in metrics)


def test_pipeline_calculates_context_metrics_only_for_verified_rows():
    rows = [{"mode": "BM25", "human_review_status": "verified",
             "relevant_chunk_ids": ["relevant-a", "relevant-b"],
             "retrieved_context_ids": ["noise", "relevant-a", "noise-2", "relevant-b"]}]
    metrics = _ragas_metric_rows(rows)
    measured = {item["metric"]: item for item in metrics if item["mode"] == "BM25"}
    assert measured["context_precision"]["value"] == 0.5
    assert measured["context_recall"]["value"] == 1.0
    assert measured["context_precision"]["status"] == "measured"
    assert all(item["value"] is None for item in metrics if item["mode"] != "BM25")


def test_llm_judged_labels_are_scored_and_kept_separate_from_human_review():
    rows = [{"mode": "BM25", "review_status": "pending_review", "human_review_status": "pending_review",
             "label_origin": "llm_judge",
             "relevant_chunk_ids": ["relevant-a"], "retrieved_context_ids": ["relevant-a"]}]
    metrics = _ragas_metric_rows(rows)
    measured = {item["metric"]: item for item in metrics if item["mode"] == "BM25"}
    assert measured["context_precision"]["value"] == 1.0
    assert measured["context_recall"]["value"] == 1.0
    assert all(item["value"] is None for item in metrics if item["mode"] != "BM25")


def test_failed_judge_rows_are_not_scored_as_zero():
    rows = [{"mode": "BM25", "review_status": "pending_review", "human_review_status": "pending_review",
             "label_origin": "unlabeled", "llm_judge_status": "failed", "relevant_chunk_ids": [],
             "retrieved_context_ids": ["chunk-a"]}]
    metrics = _ragas_metric_rows(rows)
    measured = {item["metric"]: item for item in metrics if item["mode"] == "BM25"}
    assert measured["context_precision"]["status"] == "N/A"
    assert measured["context_recall"]["status"] == "N/A"


def test_judge_batches_are_bounded_and_keep_each_candidate_once():
    chunks = [Chunk(f"chunk-{i}", "doc-a", f"text {i}", {}) for i in range(5)]
    groups = _chunks_for_judge(chunks, 500, {"question_id": "q1", "query": "question"})
    assert len(groups) > 1
    assert [chunk.chunk_id for group in groups for chunk in group] == [chunk.chunk_id for chunk in chunks]


def test_candidate_pool_uses_top_30_without_reranking_and_resumes_checkpoint(tmp_path):
    calls = []
    hits = [SearchHit(Chunk(f"chunk-{i}", "doc-a", f"text {i}", {}), 1.0, "BM25")
            for i in range(30)]

    class Service:
        class Embedder:
            _query_cache = {}

        dense = SimpleNamespace(embedder=Embedder())

        def _refresh(self):
            return tuple(hit.chunk for hit in hits), tuple(hit.chunk.chunk_id for hit in hits)

        def _check_query(self, query):
            assert query == "question"

        def search(self, query, mode, top_k, *, rerank):
            calls.append((mode, top_k, rerank))
            return SimpleNamespace(status="OK", hits=hits)

    questions = [{"question_id": "q1", "query": "question"}]
    checkpoint = tmp_path / "pool.json"
    identity = {"questions_sha256": "q", "config_sha256": "c"}
    pools, timings = _collect_candidate_pools(Service(), questions, 2,
                                               checkpoint_path=checkpoint, checkpoint_identity=identity)
    assert calls == [(mode, 30, False) for mode in ("BM25", "Dense", "Hybrid") for _ in range(2)]
    assert all(len(pools[("q1", mode)]) == 30 for mode in ("BM25", "Dense", "Hybrid"))
    assert all(len(timings[mode]) == 2 for mode in ("BM25", "Dense", "Hybrid"))
    resumed, resumed_timings = _collect_candidate_pools(
        Service(), questions, 2, checkpoint_path=checkpoint, checkpoint_identity=identity)
    assert len(calls) == 6
    assert {key: [hit.chunk.chunk_id for hit in value] for key, value in resumed.items()} == {
        key: [hit.chunk.chunk_id for hit in value] for key, value in pools.items()}
    assert resumed_timings == timings
