import os
import json
import random
import time
import cohere
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("COHERE_API_KEY") or os.getenv("CO_API_KEY")
co = cohere.ClientV2(api_key=api_key)

CORPUS_PATH = "data/corpus_v2_multisource.json"
QUERIES_PATH = "data/benchmark_queries_v2.json"

PROMPT_TEMPLATES = {
    "semantic": (
        "Write a natural everyday question (10-16 words) asking about the core finding in this medical/scientific passage, "
        "using plain English synonyms so minimal technical jargon from the passage appears. "
        "Return ONLY the query string.\n\nPassage: {text}"
    ),
    "numeric_id": (
        "Identify any specific number, dosage, percentage, year, or code in this passage and write a short search query (8-14 words) "
        "asking about it. If none exist, write a concise exact-fact query. Return ONLY the query string.\n\nPassage: {text}"
    ),
    "negation": (
        "Write a search query asking about the topic of this passage, explicitly framed with a negation/exclusion condition "
        "(e.g., using 'without', 'not', or 'excluding'). Return ONLY the query string.\n\nPassage: {text}"
    ),
    "complex": (
        "Write a detailed multi-condition question (20-30 words) asking how two specific factors in this passage interact. "
        "Return ONLY the query string.\n\nPassage: {text}"
    ),
    "long_doc": (
        "Write a focused question (10-15 words) asking about one specific detail buried inside this passage. "
        "Return ONLY the query string.\n\nPassage: {text}"
    ),
}

def main(queries_per_bucket=15):
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Group by source so every bucket tests a mix of SciFact, PubMedQA, and your medical PDFs
    sci = [d for d in corpus if d["source"] == "scifact"]
    med = [d for d in corpus if d["source"] == "pubmedqa_clinical"]
    pdf = [d for d in corpus if d["source"].startswith("medical_pdf:")]

    random.seed(42)
    pool = []
    # Pick 5 from each source per bucket (75 queries total across 5 buckets)
    for bucket_idx, category in enumerate(PROMPT_TEMPLATES.keys()):
        start = bucket_idx * 5
        docs_for_bucket = (
            sci[start : start + 5]
            + med[start : start + 5]
            + pdf[start : start + 5]
        )
        for d in docs_for_bucket:
            pool.append((category, d))

    existing = []
    if os.path.exists(QUERIES_PATH):
        with open(QUERIES_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)

    done = {(q["category"], q["gold_doc_id"]) for q in existing}
    q_counter = len(existing)

    print(f"Generating {len(pool)} balanced multi-source queries...")
    for category, doc in tqdm(pool):
        if (category, doc["doc_id"]) in done:
            continue

        prompt = PROMPT_TEMPLATES[category].format(text=doc["text"][:2000])
        query_str = None
        for _ in range(5):
            try:
                res = co.chat(
                    model="command-a-03-2025",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3
                )
                query_str = res.message.content[0].text.strip().strip('"').strip("'")
                break
            except Exception as e:
                print(f"\nRate limit pause (6.5s)... {e}")
                time.sleep(6.5)

        if query_str:
            existing.append({
                "query_id": f"qv2_{q_counter:03d}",
                "category": category,
                "source": doc["source"],
                "query": query_str,
                "gold_doc_id": doc["doc_id"]
            })
            q_counter += 1
            with open(QUERIES_PATH, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2)

        time.sleep(3.2)

    print(f"\n[SAVED] {len(existing)} multi-source queries to {QUERIES_PATH}")

if __name__ == "__main__":
    main()