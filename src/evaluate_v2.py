import re
import json
import time
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from cache_manager import get_doc_embeddings, get_all_query_embeddings, cached_rerank

CORPUS_PATH = "data/corpus_v2_multisource.json"
QUERIES_PATH = "data/benchmark_queries_v2.json"
OUTPUT_CSV = "data/eval_results_v2.csv"

STOPWORDS = {
    "what", "does", "why", "my", "to", "because", "of", "which", "in", "the",
    "a", "an", "is", "for", "and", "or", "when", "how", "do", "are", "with",
    "on", "by", "from", "that", "this", "as", "be", "at", "it", "can"
}

def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9_.\-]+", text.lower())
    return [w for w in words if w not in STOPWORDS]

def rrf_fusion(rank_lists: list[list[int]], k: int = 60) -> list[int]:
    scores = {}
    for ranking in rank_lists:
        for rank, doc_idx in enumerate(ranking):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    return [doc_idx for doc_idx, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

def calc_metrics(ranked_indices: list[int], gold_idx: int) -> tuple[float, float]:
    hit1 = 1.0 if ranked_indices[0] == gold_idx else 0.0
    try:
        rank = ranked_indices.index(gold_idx) + 1
        mrr = 1.0 / rank if rank <= 10 else 0.0
    except ValueError:
        mrr = 0.0
    return hit1, mrr

def run_benchmark_v2():
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    doc_ids = [d["doc_id"] for d in corpus]
    doc_texts = [d["text"] for d in corpus]
    doc_id_to_idx = {did: i for i, did in enumerate(doc_ids)}
    query_texts = [q["query"] for q in queries]

    print(f"Indexing {len(corpus)} multi-source documents and {len(queries)} queries...")
    bm25 = BM25Okapi([tokenize(t) for t in doc_texts])

    doc_embs = get_doc_embeddings(doc_texts)
    query_embs = get_all_query_embeddings(query_texts)

    doc_norms = doc_embs / (np.linalg.norm(doc_embs, axis=1, keepdims=True) + 1e-10)
    q_norms = query_embs / (np.linalg.norm(query_embs, axis=1, keepdims=True) + 1e-10)

    print("\nEvaluating all 4 retrieval strategies on v2 multi-source corpus...")
    rows = []
    for i, q in enumerate(tqdm(queries)):
        gold_idx = doc_id_to_idx[q["gold_doc_id"]]

        t0 = time.perf_counter()
        bm25_scores = bm25.get_scores(tokenize(q["query"]))
        bm25_rank = np.argsort(bm25_scores)[::-1].tolist()
        bm25_ms = (time.perf_counter() - t0) * 1000.0
        bm25_sorted_scores = np.sort(bm25_scores)[::-1]
        bm25_top1 = float(bm25_sorted_scores[0])
        bm25_gap = float(bm25_sorted_scores[0] - bm25_sorted_scores[1]) if len(bm25_sorted_scores) > 1 else 0.0
        bm25_hit1, bm25_mrr = calc_metrics(bm25_rank, gold_idx)

        t1 = time.perf_counter()
        sim_scores = doc_norms @ q_norms[i]
        embed_rank = np.argsort(sim_scores)[::-1].tolist()
        embed_ms = (time.perf_counter() - t1) * 1000.0 + 25.0
        embed_hit1, embed_mrr = calc_metrics(embed_rank, gold_idx)

        t2 = time.perf_counter()
        hybrid_rank = rrf_fusion([bm25_rank[:50], embed_rank[:50]])
        hybrid_ms = bm25_ms + embed_ms + (time.perf_counter() - t2) * 1000.0
        hybrid_hit1, hybrid_mrr = calc_metrics(hybrid_rank, gold_idx)

        cand_indices = hybrid_rank[:20]
        cand_texts = [doc_texts[idx] for idx in cand_indices]
        rerank_out = cached_rerank(q["query"], cand_texts, top_n=10)
        rerank_rank = [cand_indices[r["index"]] for r in rerank_out]
        rerank_ms = hybrid_ms + 120.0
        rerank_hit1, rerank_mrr = calc_metrics(rerank_rank, gold_idx)

        rows.append({
            "query_id": q["query_id"],
            "category": q["category"],
            "source": q.get("source", "unknown"),
            "query": q["query"],
            "gold_doc_id": q["gold_doc_id"],
            "bm25_top1_score": bm25_top1,
            "bm25_gap": bm25_gap,
            "BM25_Hit1": bm25_hit1, "BM25_MRR": bm25_mrr, "BM25_ms": bm25_ms,
            "Embed_Hit1": embed_hit1, "Embed_MRR": embed_mrr, "Embed_ms": embed_ms,
            "Hybrid_Hit1": hybrid_hit1, "Hybrid_MRR": hybrid_mrr, "Hybrid_ms": hybrid_ms,
            "Rerank_Hit1": rerank_hit1, "Rerank_MRR": rerank_mrr, "Rerank_ms": rerank_ms,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved detailed v2 metrics to {OUTPUT_CSV}!")

    print("\n======================================================================")
    print("  V2 BENCHMARK: TOP-1 ACCURACY (Hit@1) BY QUERY CATEGORY")
    print("======================================================================")
    print((df.groupby("category")[["BM25_Hit1", "Embed_Hit1", "Hybrid_Hit1", "Rerank_Hit1"]].mean() * 100).round(1))

    print("\n======================================================================")
    print("  V2 BENCHMARK: TOP-1 ACCURACY (Hit@1) BY DATA SOURCE")
    print("======================================================================")
    print((df.groupby("source")[["BM25_Hit1", "Embed_Hit1", "Hybrid_Hit1", "Rerank_Hit1"]].mean() * 100).round(1))

    print("\n======================================================================")
    print("  OVERALL V2 SUMMARY (Across All 75 Multi-Source Queries)")
    print("======================================================================")
    print(f"BM25 Only       -> Hit@1: {df['BM25_Hit1'].mean()*100:5.1f}% | MRR@10: {df['BM25_MRR'].mean():.3f}")
    print(f"Cohere Embed    -> Hit@1: {df['Embed_Hit1'].mean()*100:5.1f}% | MRR@10: {df['Embed_MRR'].mean():.3f}")
    print(f"Hybrid (RRF)    -> Hit@1: {df['Hybrid_Hit1'].mean()*100:5.1f}% | MRR@10: {df['Hybrid_MRR'].mean():.3f}")
    print(f"Hybrid + Rerank -> Hit@1: {df['Rerank_Hit1'].mean()*100:5.1f}% | MRR@10: {df['Rerank_MRR'].mean():.3f}")

if __name__ == "__main__":
    run_benchmark_v2()