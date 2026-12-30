import os
import json
import random
import cohere
from datasets import load_dataset
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("COHERE_API_KEY") or os.getenv("CO_API_KEY")
if not api_key:
    raise ValueError("COHERE_API_KEY (or CO_API_KEY) not found in environment or .env.")
co = cohere.ClientV2(api_key=api_key)

DATA_DIR = "data"
PDF_DIR = os.path.join(DATA_DIR, "medical_pdfs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

CORPUS_PATH = os.path.join(DATA_DIR, "corpus_v2_multisource.json")

def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Splits long medical textbook text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if len(chunk) > 200:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def load_local_medical_pdfs(max_chunks: int = 100) -> list[dict]:
    """Reads any .pdf files placed inside data/medical_pdfs/ and chunks them."""
    docs = []
    if not os.path.exists(PDF_DIR):
        return docs

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print("[INFO] No PDFs found in data/medical_pdfs/ (skipping local PDFs).")
        return docs

    print(f"[LOADING] Found {len(pdf_files)} medical PDF(s) in {PDF_DIR}...")
    idx = 0
    for filename in pdf_files:
        reader = PdfReader(os.path.join(PDF_DIR, filename))
        page_slice = reader.pages[15:85] if len(reader.pages) > 85 else reader.pages
        full_text = "\n".join(page.extract_text() or "" for page in page_slice)
        chunks = chunk_text(full_text)
        for c in chunks:
            if idx >= max_chunks:
                break
            docs.append({
                "doc_id": f"medpdf_{idx:03d}",
                "source": f"medical_pdf:{filename}",
                "title": filename,
                "text": c,
                "meta": {}
            })
            idx += 1
    print(f"[ADDED] {len(docs)} chunks from local medical PDFs.")
    return docs

def build_multisource_corpus(scifact_docs=150, medqa_docs=150):
    """Combines 3 sources: SciFact abstracts + Medical Textbook/QA corpus + Local Medical PDFs."""
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            corpus = json.load(f)
        print(f"[LOADED] {len(corpus)} multi-source docs from {CORPUS_PATH}")
        return corpus

    corpus = []
    random.seed(42)

    print("1/3 Loading BEIR SciFact abstracts...")
    ds_sci = load_dataset("mteb/scifact", "corpus", split="corpus").shuffle(seed=42).select(range(scifact_docs))
    for i, row in enumerate(ds_sci):
        corpus.append({
            "doc_id": f"sci_{i:03d}",
            "source": "scifact",
            "title": row["title"],
            "text": f"{row['title']}. {row['text']}",
            "meta": {}
        })

    print("2/3 Loading Medical QA / Clinical passages (qiaojin/PubMedQA)...")
    ds_med = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train").shuffle(seed=42).select(range(medqa_docs))
    for i, row in enumerate(ds_med):
        contexts = " ".join(row["context"]["contexts"])
        corpus.append({
            "doc_id": f"med_{i:03d}",
            "source": "pubmedqa_clinical",
            "title": row["question"][:80],
            "text": f"Clinical Context: {contexts}\nConclusion: {row['long_answer']}",
            "meta": {"orig_question": row["question"]}
        })

    print("3/3 Checking data/medical_pdfs/ for local medical books...")
    pdf_docs = load_local_medical_pdfs(max_chunks=100)
    corpus.extend(pdf_docs)

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2)
    print(f"\n[SAVED] {len(corpus)} total multi-source documents to {CORPUS_PATH}")
    return corpus

if __name__ == "__main__":
    build_multisource_corpus(scifact_docs=150, medqa_docs=150)