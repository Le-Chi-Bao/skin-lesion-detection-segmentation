# WP6E RAG Evaluation

The current RAGAS evaluation report is [RAGAS_EVALUATION_REPORT.md](RAGAS_EVALUATION_REPORT.md). Detailed outputs are generated under `runtime/rag/ragas_evaluation/`. Install the pinned evaluation dependencies separately from the demo/runtime dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-rag-evaluation.txt
.venv\Scripts\python.exe scripts\rag_evaluate.py --repeats 3 --judge-labels
```

The evaluator preserves the original 40 WP6E questions and retrieves Top-30 candidates from BM25, Dense, and Hybrid without reranking. It judges each unique chunk in the union pool once per question through OpenRouter. Candidate selection comes from retrieval rankings; the source document/page hint does not restrict the pool. Relevance labels and exact supporting quotes are written to `runtime/rag/ragas_evaluation/llm_judged_labels.json`; neither the source question file nor human-review status is changed.

Precision@5, Recall@5, MRR@10, nDCG@5, and custom RAGAS Context Precision/Recall are computed separately for each method. Recall is pool-relative: its denominator is the relevant chunk IDs found by the judge in the union of the three Top-30 lists. The report records the judge model/provider, requests, provider usage/cost when returned, failures, and the label origin. Judge failures remain unscored (`N/A`), not zero. Retrieval latency excludes judge calls. This evaluation compares the three retrievers without reranking or answer generation.

The run-level OpenRouter cap is 500 requests, including embedding and judge calls. The evaluator creates/updates the fingerprint-isolated Chroma collection once during its excluded Dense warm-up when vectors for the configured embedding model are absent. It then measures against that collection without upserting vectors. Dense and Hybrid query embeddings are cached within each retrieval repeat group. Authorization is checked before each external request and retry.

The selected stage models in `config/rag.local.json` are Qwen3 Embedding 8B, Cohere Rerank 4 Fast, Claude Sonnet 4.6, and GPT-5.5 for embedding, reranking, generation, and judge respectively. Reranking and generation remain outside this retrieval benchmark. The synthetic Qwen embedding diagnostic now passes for both minimal and production-shaped payloads. OpenRouter returns the same model ID with canonical casing, so response validation compares model IDs case-insensitively and still rejects any other model change.

On 2026-12-01 a live RAGAS attempt retrieved candidates through question `q20`, then stopped at `q21` Dense after OpenRouter returned `openrouter_rate_limited` on the bounded retry. After checkpoint support was added, a retry stopped at `q01` Dense with the same status; it saved the completed `q01` BM25 pool. No judge request or final metrics were produced. The evaluator checkpoints completed Top-30 pools as chunk IDs and timings under the output directory; a later run with the same questions/config/corpus/model/repeats resumes those pools without repeating their requests. The local browser test using the corpus still requires `RAG_LIVE_TESTS=1`.

Outputs include `results.json`, `per_question.csv`, `retrieval_comparison.csv`, `ragas_metrics.csv`, charts, and the separate LLM label file. `N/A` is serialized as null and is never plotted as zero. Existing historical outputs and the [RAGAS report](RAGAS_EVALUATION_REPORT.md) record the evidence available at their run time.

The 15-question [human annotation template](../data/rag/evaluation_review_template.csv) remains an independent review process. Human labels use `review_status=verified`; LLM judgments are not human or expert review and do not establish clinical accuracy. OpenRouter processing is limited to the eight hash-bound documents authorized by [local indexing consent](../data/rag/local_indexing_consent.json); the API key remains in ignored `.env`.
