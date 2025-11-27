# faiss_index.py
import csv
import json
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import os

CSV_FILE = "data/iitb_info.csv"
INDEX_FILE = "faiss.index"
DATA_FILE = "docs.json"
EMB_MODEL = "all-MiniLM-L6-v2"

def build_faiss_index():
    model = SentenceTransformer(EMB_MODEL)

    docs = []
    texts = []
    metas = []

    # Load CSV
    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            text = r["text"].strip().replace("\n", " ")
            docs.append(text)
            metas.append({"title": r["title"], "category": r["category"]})
            texts.append(text)

    # Encode embeddings
    print("Generating embeddings...")
    embeddings = model.encode(texts, convert_to_numpy=True)

    dim = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # Save index
    faiss.write_index(index, INDEX_FILE)

    # Save metadata
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump({"docs": docs, "metas": metas}, f, indent=2)

    print("FAISS index built with:", len(docs), "documents")


if __name__ == "__main__":
    build_faiss_index()