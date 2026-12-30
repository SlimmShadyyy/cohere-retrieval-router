# Adaptive Retrieval Router: When More Retrieval Isn't Better

An empirical study of lexical retrieval, dense embeddings, hybrid search, cross-encoder reranking, and adaptive query routing for Retrieval-Augmented Generation (RAG).

This project investigates whether applying increasingly sophisticated retrieval strategies always improves retrieval quality, and whether lightweight query-aware routing can achieve competitive accuracy with lower computational overhead.

## Key Findings

- **Reranking is not universally superior.** Hybrid + Rerank achieved 94.7% Hit@1 on the V1 benchmark, but standalone Cohere Embed outperformed it on the V2 multi-source benchmark.
- **Adaptive routing maintains competitive accuracy.** The heuristic router achieved 94.7% Hit@1 across both benchmarks.
- **Hybrid retrieval can degrade performance.** On medical PDF queries, standalone dense retrieval achieved 84% Hit@1, compared with 60% for unweighted Reciprocal Rank Fusion (RRF).
- **Retrieval behaviour is dataset-dependent.** Negation, exact identifiers, document structure, and semantic paraphrasing influence the effectiveness of different retrieval strategies.
- **Selective retrieval reduces computational overhead.** The V2 heuristic router achieved an estimated average retrieval latency of 11.0 ms without invoking the reranker.

## 1. Project Overview

Modern RAG systems frequently combine dense embeddings, lexical search, and cross-encoder reranking into a fixed retrieval pipeline.

However, not every query requires the same retrieval strategy.

Exact identifiers may benefit from lexical matching, semantic paraphrases may favour dense embeddings, and logically complex queries may require additional relevance evaluation.

This project explores an alternative approach: dynamically selecting retrieval strategies using lightweight query features and retrieval confidence signals.

### Research Questions

1. Where do lexical and embedding-based retrieval methods fail?
2. Does hybrid retrieval consistently outperform standalone retrieval?
3. When does cross-encoder reranking improve or degrade retrieval accuracy?
4. Can adaptive routing maintain retrieval quality while reducing estimated latency and reranker usage?

## 2. Retrieval Strategies

| Strategy | Description |
|---|---|
| BM25 | Traditional lexical retrieval based on term relevance |
| Cohere Embed | Dense semantic retrieval using `embed-v4.0` |
| Hybrid Retrieval | BM25 and dense retrieval combined using RRF |
| Hybrid + Rerank | Hybrid candidates refined using `rerank-v3.5` |
| Heuristic Router | Rule-based selection of retrieval strategies |
| Learned ML Router | Cross-validated logistic regression for strategy selection |

## 3. System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Query Feature Extraction]
    A --> C[BM25 Scoring]
    C --> D[Lexical Confidence Signals]
    B --> E[Adaptive Router]
    D --> E
    E --> F[BM25]
    E --> G[Cohere Embed]
    E --> H[Hybrid RRF]
    E --> I[Hybrid + Rerank]
    F --> J[Ranked Documents]
    G --> J
    H --> J
    I --> J
```

The routing architecture uses lightweight features to select a retrieval strategy rather than applying every retrieval component to every query.

The current implementation evaluates routing decisions offline using precomputed retrieval results.

## 4. Benchmark Design

Two experimental benchmarks were constructed to investigate retrieval behaviour across different document environments.

### V1: Failure-Oriented Scientific Corpus

- 200 scientific abstracts sampled from `mteb/scifact`
- 60 engineered hard-negative documents
- 260 total documents
- 75 generated benchmark queries
- 15 queries per failure category

Hard-negative documents are deliberately constructed to resemble relevant documents while containing conflicting identifiers or logical conditions.

### V2: Multi-Source Biomedical Corpus

| Data Source | Documents |
|---|---:|
| SciFact | 150 |
| PubMedQA | 150 |
| Medical PDF chunks | 100 |
| **Total** | **400** |

The V2 benchmark contains 75 queries distributed across three document sources and five query categories.

PDF content is extracted and divided into overlapping text chunks to preserve contextual information around chunk boundaries.

## 5. Retrieval Failure Modes

| Category | Description |
|---|---|
| `numeric_id` | Exact identifiers, version numbers, and numerical constraints |
| `semantic` | Paraphrased queries with limited lexical overlap |
| `negation` | Queries involving exclusions or negative constraints |
| `complex` | Queries containing multiple conditions or relationships |
| `long_doc` | Specific information embedded within longer documents |

## 6. Evaluation Metrics

- **Hit@1:** Percentage of queries for which the correct document is ranked first.
- **MRR@10:** Mean reciprocal rank of the correct document within the first ten results.
- **Average Latency:** Local retrieval measurements combined with estimated API overhead.
- **Rerank Usage:** Percentage of queries routed through the reranking pipeline.

## 7. Benchmark Results

### V1 — 260 Documents, 75 Queries

| Strategy | Hit@1 | MRR@10 | Avg. Latency | Rerank Usage |
|---|---:|---:|---:|---:|
| BM25 | 72.0% | 0.797 | 2.0 ms | 0.0% |
| Cohere Embed | 64.0% | 0.804 | 25.2 ms | 0.0% |
| Hybrid (RRF) | 73.3% | 0.815 | 27.3 ms | 0.0% |
| Hybrid + Rerank | 94.7% | 0.953 | 147.3 ms | 100.0% |
| **Heuristic Router** | **94.7%** | **0.962** | **39.6 ms** | **22.7%** |
| Learned ML Router | 90.7% | 0.918 | 33.5 ms | 20.0% |

The heuristic router matched the top-1 accuracy of always-on reranking while reducing estimated average latency by approximately 73.1% and reranker usage by 77.3%.

### V2 — 400 Documents, 75 Queries

| Strategy | Hit@1 | MRR@10 | Avg. Latency | Rerank Usage |
|---|---:|---:|---:|---:|
| BM25 | 84.0% | 0.899 | 3.4 ms | 0.0% |
| Cohere Embed | 93.3% | 0.963 | 25.8 ms | 0.0% |
| Hybrid (RRF) | 85.3% | 0.920 | 29.4 ms | 0.0% |
| Hybrid + Rerank | 90.7% | 0.937 | 149.4 ms | 100.0% |
| **Heuristic Router V2** | **94.7%** | **0.973** | **11.0 ms** | **0.0%** |
| Learned ML Router V2 | 93.3% | 0.967 | 14.6 ms | 5.3% |

On the V2 benchmark, the heuristic router achieved the highest reported Hit@1 and MRR@10 while avoiding reranking entirely.

Compared with always-on reranking, the reported estimated latency was approximately 92.6% lower.

> Latency values are estimates based on local retrieval measurements and assumed API overheads of 25 ms for embeddings and 120 ms for reranking. They are not measured end-to-end production response times.

## 8. Failure-Mode Analysis

### V1: Hit@1 by Query Category

| Category | BM25 | Embed | Hybrid | Rerank |
|---|---:|---:|---:|---:|
| Complex | 100% | 100% | 100% | 100% |
| Long Document | 100% | 80% | 100% | 100% |
| Negation | 20% | 0% | 20% | 93.3% |
| Numeric ID | 100% | 60% | 100% | 100% |
| Semantic | 40% | 80% | 46.7% | 80% |

![V1 Retrieval Failure Modes](failure_modes_chart.png)

Dense embeddings struggled with engineered negation traps and exact identifiers, while BM25 performed strongly on lexical constraints.

Reranking substantially improved negation retrieval accuracy.

### V2: Hit@1 by Query Category

| Category | BM25 | Embed | Hybrid | Rerank |
|---|---:|---:|---:|---:|
| Complex | 86.7% | 93.3% | 93.3% | 93.3% |
| Long Document | 80.0% | 93.3% | 73.3% | 100% |
| Negation | 93.3% | 93.3% | 93.3% | 73.3% |
| Numeric ID | 80.0% | 93.3% | 80.0% | 93.3% |
| Semantic | 80.0% | 93.3% | 86.7% | 93.3% |

Unlike V1, dense retrieval performed consistently across all five V2 query categories.

Notably, reranking reduced negation accuracy from 93.3% to 73.3% relative to standalone embeddings.

These observations suggest that retrieval failure patterns are sensitive to benchmark construction and document characteristics.

## 9. Source-Wise Retrieval Analysis

| Data Source | BM25 | Embed | Hybrid | Rerank |
|---|---:|---:|---:|---:|
| Medical PDF | 52% | **84%** | 60% | 76% |
| PubMedQA | 100% | 96% | 96% | 100% |
| SciFact | 100% | 100% | 100% | 96% |

![V2 Retrieval Performance by Data Source](v2_by_source_chart.png)

The medical PDF subset demonstrates a limitation of unweighted rank fusion.

Combining lexical and semantic rankings reduced Hit@1 from 84% for dense retrieval alone to 60% for hybrid retrieval.

Reranking partially recovered this loss, reaching 76%, but did not outperform standalone embeddings.

This highlights the importance of evaluating individual retrieval components before combining them.

## 10. Adaptive Routing

### Heuristic Router

The heuristic router selects retrieval strategies using manually defined decision rules.

Features include:

- Exact identifier and numerical patterns
- Negation indicators
- Query length
- BM25 top-ranked document score
- BM25 confidence gap
- Source metadata in V2

The BM25 confidence gap represents the difference between the scores of the two highest-ranked documents.

A larger gap may indicate stronger lexical confidence, although it does not guarantee correctness.

### Learned ML Router

The learned router uses logistic regression to predict a suitable retrieval strategy.

Training labels are derived from the cheapest evaluated strategy that successfully retrieves the correct document, with reranking used as a fallback class.

The V2 implementation incorporates:

- Balanced class weights
- Stratified cross-validation
- Adaptive fold count based on class frequency
- Lightweight query and retrieval features

The learned router is evaluated using out-of-fold predictions.

### Accuracy–Latency Trade-off

![Retrieval Accuracy and Latency](pareto_frontier.png)

The V1 benchmark demonstrates that selective reranking can preserve aggregate retrieval accuracy while reducing estimated computational overhead.

The V2 benchmark further suggests that reranking may be unnecessary for certain document distributions.

## 11. Caching and API Efficiency

The project implements disk-based caching to minimise repeated Cohere API requests during experimentation.

Features include:

- SHA-256-based cache identifiers
- Batched document embedding generation
- Batched query embedding generation
- Cached reranker relevance scores
- Automatic retry and backoff
- NumPy-based embedding storage

Document embeddings are generated using `search_document`, while query embeddings use `search_query`.

The V2 evaluation explicitly normalises embeddings before calculating cosine similarity.

Caching allows retrieval and routing experiments to be repeated without regenerating embeddings or reranking identical candidate sets.

## 12. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Embedding Model | Cohere Embed v4.0 |
| Reranking Model | Cohere Rerank v3.5 |
| Query Generation | Cohere Command A |
| Lexical Retrieval | rank-bm25 |
| Machine Learning | scikit-learn |
| Numerical Computing | NumPy |
| Data Analysis | Pandas |
| Dataset Loading | Hugging Face Datasets |
| PDF Processing | pypdf |
| Visualisation | Matplotlib, Seaborn |
| Caching | NumPy, JSON, SHA-256 |

## 13. Repository Structure

```text
cohere-retrieval-router/
├── src/
│   ├── build_dataset.py
│   ├── build_multisource_dataset.py
│   ├── build_queries_v2.py
│   ├── cache_manager.py
│   ├── evaluate.py
│   ├── evaluate_v2.py
│   ├── router.py
│   ├── router_v2.py
│   └── playground.py
├── data/
│   ├── medical_pdfs/
│   ├── corpus.json
│   ├── benchmark_queries.json
│   ├── corpus_v2_multisource.json
│   ├── benchmark_queries_v2.json
│   ├── eval_results.csv
│   └── eval_results_v2.csv
├── cache/
├── failure_modes_chart.png
├── pareto_frontier.png
├── v2_by_source_chart.png
└── README.md
```

## 14. Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/SlimmShadyyy/cohere-retrieval-router.git
cd cohere-retrieval-router
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install cohere rank-bm25 numpy pandas scikit-learn matplotlib seaborn tqdm python-dotenv datasets pypdf
```

### Configure Cohere API Credentials

Create a `.env` file in the project root:

```env
COHERE_API_KEY=your_api_key_here
```

Ensure that `.env` is excluded from version control.

## 15. Running the Experiments

Run all commands from the repository root.

### V1 Benchmark

```bash
python src/build_dataset.py
python src/evaluate.py
python src/router.py
```

### V2 Benchmark

Place the required medical PDF in `data/medical_pdfs/` before constructing the multi-source dataset.

```bash
python src/build_multisource_dataset.py
python src/build_queries_v2.py
python src/evaluate_v2.py
python src/router_v2.py
```

### Retrieval Sanity Checks

```bash
python src/playground.py
```

Existing datasets and cached API responses can be reused across experimental runs.

## 16. Limitations

This project is an exploratory retrieval study rather than a production-validated RAG system.

- Each benchmark contains only 75 queries.
- Generated queries and relevance labels require independent human validation.
- Latency measurements incorporate assumed API overhead rather than live end-to-end network measurements.
- V1 and V2 differ in corpus composition, query construction, and reranking candidate counts, limiting direct causal comparisons.
- The V2 router uses source metadata. If the source is derived from the gold document and unavailable at inference time, this introduces potential information leakage.
- Heuristic thresholds require validation on independent, unseen queries.
- Routing is evaluated offline using precomputed strategy outcomes.
- Retrieval accuracy does not directly establish final LLM answer accuracy.

The reported results should therefore be interpreted within the context of the experimental benchmarks.

## 17. Future Work

- [ ] Evaluate source-independent routing without gold-derived metadata
- [ ] Introduce independent training, validation, and test datasets
- [ ] Measure actual uncached API latency and throughput
- [ ] Implement an end-to-end adaptive retrieval pipeline
- [ ] Investigate weighted Reciprocal Rank Fusion
- [ ] Compare alternative embedding and reranking models
- [ ] Evaluate different PDF chunk sizes and overlap strategies
- [ ] Extend evaluation to larger retrieval benchmarks
- [ ] Measure end-to-end RAG answer quality
- [ ] Include model configuration in embedding cache identifiers

## Conclusion

The results demonstrate that adding retrieval components does not necessarily improve retrieval quality.

While reranking significantly improved performance on the engineered V1 benchmark, standalone dense retrieval proved more effective than hybrid retrieval with reranking on the V2 multi-source benchmark.

Adaptive retrieval offers a promising direction for balancing retrieval accuracy, computational efficiency, and API usage.

Rather than applying the most sophisticated retrieval pipeline to every query, this study investigates how retrieval strategies can be selected according to the characteristics of the underlying problem.

**Better retrieval is not always about adding more models. Sometimes, it is about knowing when to use them.**

## Author

**Ananniya Acharya**

AI Engineering · Information Retrieval · Retrieval-Augmented Generation

GitHub: [SlimmShadyyy](https://github.com/SlimmShadyyy)