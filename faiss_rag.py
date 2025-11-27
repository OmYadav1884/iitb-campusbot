# faiss_rag.py
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from groq_llm import call_groq

INDEX_FILE = "faiss.index"
DATA_FILE = "docs.json"
EMB_MODEL = "all-MiniLM-L6-v2"

model = SentenceTransformer(EMB_MODEL)

# Load index + data
index = faiss.read_index(INDEX_FILE)

with open(DATA_FILE, "r", encoding="utf-8") as f:
    store = json.load(f)
docs = store["docs"]
metas = store["metas"]

def retrieve(query, k=5):
    emb = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(emb, k)

    ctx = []
    for i, d in zip(indices[0], distances[0]):
        ctx.append((docs[i], metas[i], float(d)))
    return ctx

def answer_query(query):
    ctx = retrieve(query)

    ctx_text = ""
    for doc, meta, dist in ctx:
        ctx_text += f"[{meta['title']}] {doc}\n\n"

    prompt = f"""
Use ONLY the context below.  
If the answer is there, give it.  
If not, say "I don't have that information in the dataset."

CONTEXT:
{ctx_text}

QUESTION:
{query}

ANSWER:
"""

    answer = call_groq(prompt)
    return answer, ctx
