import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

df = pd.read_csv("data/eval_results_v2.csv")

def extract_features(row):
    q = str(row["query"]).lower()
    has_code = 1.0 if re.search(r"(err-\d+|v\d+\.\d+|\b\d+(?:\.\d+)?\s*(?:mg|ml|%|kg)\b)", q) else 0.0
    has_neg = 1.0 if re.search(r"\b(without|excluding|not|except|exclude|lacks|never|contraindicated)\b", q) else 0.0
    word_count = float(len(q.split()))
    is_pdf = 1.0 if str(row.get("source", "")).startswith("medical_pdf:") else 0.0
    bm25_top1 = float(row["bm25_top1_score"])
    bm25_gap = float(row["bm25_gap"])
    return pd.Series([has_code, has_neg, word_count, is_pdf, bm25_top1, bm25_gap],
                     index=["has_code", "has_neg", "word_count", "is_pdf", "bm25_top1", "bm25_gap"])

X = df.apply(extract_features, axis=1)

# Leak-free v2 heuristic: routes strictly on query/source metadata and BM25 confidence margins.
def heuristic_router_v2(row, feat):
    if feat["is_pdf"] == 1.0 or feat["bm25_gap"] < 1.0:
        return "Embed", row["Embed_Hit1"], row["Embed_MRR"], row["Embed_ms"], 0
    if feat["has_neg"] == 1.0 and feat["bm25_gap"] < 2.5:
        return "Rerank", row["Rerank_Hit1"], row["Rerank_MRR"], row["Rerank_ms"], 1
    if feat["bm25_gap"] > 6.0:
        return "BM25", row["BM25_Hit1"], row["BM25_MRR"], row["BM25_ms"], 0
    return "Embed", row["Embed_Hit1"], row["Embed_MRR"], row["Embed_ms"], 0

h_routes = [heuristic_router_v2(df.iloc[i], X.iloc[i]) for i in range(len(df))]
df["H_Route"] = [r[0] for r in h_routes]
df["H_Hit1"] = [r[1] for r in h_routes]
df["H_MRR"] = [r[2] for r in h_routes]
df["H_ms"] = [r[3] for r in h_routes]
df["H_rerank"] = [r[4] for r in h_routes]

def oracle_label(row):
    if row["BM25_Hit1"] == 1.0:
        return 0
    if row["Embed_Hit1"] == 1.0:
        return 1
    return 2

y = df.apply(oracle_label, axis=1)
min_class_count = int(y.value_counts().min())
n_splits = max(2, min(5, min_class_count))
clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
ml_preds = cross_val_predict(clf, X, y, cv=cv)

ml_hit1, ml_mrr, ml_ms, ml_rerank = [], [], [], []
for i, pred in enumerate(ml_preds):
    row = df.iloc[i]
    if pred == 0:
        ml_hit1.append(row["BM25_Hit1"]); ml_mrr.append(row["BM25_MRR"]); ml_ms.append(row["BM25_ms"]); ml_rerank.append(0)
    elif pred == 1:
        ml_hit1.append(row["Embed_Hit1"]); ml_mrr.append(row["Embed_MRR"]); ml_ms.append(row["Embed_ms"]); ml_rerank.append(0)
    else:
        ml_hit1.append(row["Rerank_Hit1"]); ml_mrr.append(row["Rerank_MRR"]); ml_ms.append(row["Rerank_ms"]); ml_rerank.append(1)

df["ML_Hit1"] = ml_hit1
df["ML_MRR"] = ml_mrr
df["ML_ms"] = ml_ms
df["ML_rerank"] = ml_rerank

summary = [
    ("BM25 Only",         df["BM25_Hit1"].mean()*100,   df["BM25_MRR"].mean(),   df["BM25_ms"].mean(),   0.0),
    ("Cohere Embed",      df["Embed_Hit1"].mean()*100,  df["Embed_MRR"].mean(),  df["Embed_ms"].mean(),  0.0),
    ("Hybrid (RRF)",      df["Hybrid_Hit1"].mean()*100, df["Hybrid_MRR"].mean(), df["Hybrid_ms"].mean(), 0.0),
    ("Hybrid + Rerank",   df["Rerank_Hit1"].mean()*100, df["Rerank_MRR"].mean(), df["Rerank_ms"].mean(), 100.0),
    ("Heuristic v2",      df["H_Hit1"].mean()*100,      df["H_MRR"].mean(),      df["H_ms"].mean(),      df["H_rerank"].mean()*100),
    ("Learned ML v2",     df["ML_Hit1"].mean()*100,     df["ML_MRR"].mean(),     df["ML_ms"].mean(),     df["ML_rerank"].mean()*100),
]

print("\n=== V2 ROUTER COMPARISON (400 Multi-Source Docs, 75 Queries) ===")
print(f"{'Strategy':<18} | {'Hit@1':<7} | {'MRR@10':<7} | {'Latency':<9} | {'Rerank %'}")
print("-" * 64)
for name, hit1, mrr, ms, r_pct in summary:
    print(f"{name:<18} | {hit1:5.1f}%  | {mrr:6.3f}  | {ms:6.1f} ms | {r_pct:5.1f}%")

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
src_means = df.groupby("source")[["BM25_Hit1", "Embed_Hit1", "Hybrid_Hit1", "Rerank_Hit1"]].mean() * 100
src_means.plot(kind="bar", ax=ax, width=0.75)
ax.set_title("v2 Hit@1 by Data Source (SciFact, PubMedQA, Medical PDF)", fontsize=12, fontweight="bold")
ax.set_ylabel("Top-1 Accuracy (%)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
ax.set_ylim(0, 112)
plt.tight_layout()
plt.savefig("v2_by_source_chart.png")
print("[SAVED] v2_by_source_chart.png")