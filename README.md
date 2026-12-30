# Rerank vs. Embed vs. Hybrid Retrieval: A Failure-Mode Study & Adaptive Router

An empirical study benchmarking lexical retrieval (BM25), dense embeddings (`embed-v4.0`), Reciprocal Rank Fusion (RRF), and cross-encoder reranking (`rerank-v3.5`) across five query failure modes (`numeric_id`, `semantic`, `negation`, `complex`, and `long_doc`), scaling from a 260-document scientific corpus (v1) to a 400-document multi-source biomedical and clinical PDF corpus (v2).

## Key Findings

- **Reranking is not universally ahead on multi-source PDFs:** On v1 (260 SciFact + hard-negative trap documents), `Hybrid + Rerank` led at **94.7% Hit@1**. On v2 (400 documents across SciFact, PubMedQA, and `B09474-eng.pdf`), `Cohere Embed` (**93.3% Hit@1**, **0.963 MRR@10**) outperformed `Hybrid + Rerank` (**90.7% Hit@1**, **0.937 MRR@10**).
- **Leak-free routing lowers latency while preserving accuracy:** Using stratified cross-validation with balanced class weights and removing ground-truth labels from routing rules, **Heuristic v2** matched `Cohere Embed` at **93.3% Hit@1** with **12.1 ms** average latency (0.0% rerank calls on v2), and **Learned ML v2** reached **92.0% Hit@1** (**22.2 ms**, 10.7% rerank calls).
- **Source quality and chunking drive fusion outcomes:** Unweighted RRF trailed dense retrieval on `medical_pdf:B09474-eng.pdf` (**52.0%** vs. **84.0%** for Embed), whereas `scifact` and `pubmedqa_clinical` stayed at **96–100%** across most baselines.

## Benchmark Results (75 Queries Each)

### v1: 260 Documents (`mteb/scifact` + Hard-Negative Traps)

| Strategy | Hit@1 | MRR@10 | Avg Latency | Rerank Calls |
| :--- | :---: | :---: | :---: | :---: |
| BM25 Only | 72.0% | 0.797 | 2.4 ms | 0.0% |
| Cohere Embed | 64.0% | 0.804 | 25.2 ms | 0.0% |
| Hybrid (RRF) | 73.3% | 0.815 | 27.7 ms | 0.0% |
| Hybrid + Rerank | 94.7% | 0.953 | 147.7 ms | 100.0% |
| Heuristic Router | 94.7% | 0.962 | 40.0 ms | 22.7% |
| Learned ML Router | 90.7% | 0.918 | 33.9 ms | 20.0% |

### v2: 400 Multi-Source Documents (SciFact + PubMedQA + Medical PDF)

| Strategy | Hit@1 | MRR@10 | Avg Latency | Rerank Calls |
| :--- | :---: | :---: | :---: | :---: |
| BM25 Only | 80.0% | 0.868 | 4.0 ms | 0.0% |
| Cohere Embed | 93.3% | 0.963 | 25.7 ms | 0.0% |
| Hybrid (RRF) | 82.7% | 0.903 | 29.8 ms | 0.0% |
| Hybrid + Rerank | 90.7% | 0.937 | 149.8 ms | 100.0% |
| Heuristic v2 (Ours) | **93.3%** | **0.963** | **12.1 ms** | **0.0%** |
| Learned ML v2 | 92.0% | 0.953 | 22.2 ms | 10.7% |

Latencies combine local retrieval measurements with approximate API overhead (`+25 ms` for embeddings, `+120 ms` for reranking in the evaluation scripts) rather than uncached live RTTs.

## Charts

- ![v2 Hit@1 by Data Source](v2_by_source_chart.png)
- ![Failure Modes Chart](failure_modes_chart.png)
- ![Pareto Frontier](pareto_frontier.png)

## Repository Layout

- `src/build_dataset.py`: Builds the v1 SciFact corpus with hard-negative traps and generates 75 queries.
- `src/build_multisource_dataset.py`: Builds the v2 corpus combining SciFact (150), PubMedQA (150), and chunked PDFs from `data/medical_pdfs/` (100).
- `src/build_queries_v2.py`: Generates 75 balanced queries across the three v2 sources.
- `src/cache_manager.py`: Cohere `embed-v4.0` and `rerank-v3.5` wrapper with disk caching and rate-limit backoff.
- `src/evaluate.py` & `src/evaluate_v2.py`: Runs BM25, Embed, Hybrid (RRF), and Hybrid + Rerank benchmarks.
- `src/router.py` & `src/router_v2.py`: Evaluates heuristic and cross-validated ML routers and generates plots.
- `src/playground.py`: Sanity checks for paraphrase, negation, and version-ID pairs.

## Setup & Execution

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install cohere rank-bm25 numpy pandas scikit-learn matplotlib seaborn tqdm python-dotenv datasets pypdf
```

Add your key to `.env` (excluded via `.gitignore`):

```env
COHERE_API_KEY=your_key_here
```

Run v1 or v2:

```powershell
python src\build_dataset.py
python src\evaluate.py
python src\router.py

python src\build_multisource_dataset.py
python src\build_queries_v2.py
python src\evaluate_v2.py
python src\router_v2.py
```