# rag_engine.py
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from groq_llm import call_groq   # your LLM wrapper

PERSIST_DIR = "chroma_db"
EMBED_MODEL = "all-MiniLM-L6-v2"

# get collection (always works)
def get_collection():
    client = chromadb.Client(
        Settings(
            persist_directory=PERSIST_DIR,
            anonymized_telemetry=False
        )
    )
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    col = client.get_or_create_collection(name="iitb", embedding_function=ef)
    return col

# safe retrieval
def retrieve(query):
    col = get_collection()
    result = col.query(
        query_texts=[query],
        n_results=5,
        include=["documents", "metadatas"]
    )
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    ctx = []
    for doc, meta in zip(docs, metas):
        ctx.append((doc, meta))

    return ctx

def answer_query_safe(question):
    ctx = retrieve(question)

    # If NOTHING is retrieved — safe fallback
    if len(ctx) == 0:
        return "I don't have that information in the dataset.", []

    # Build prompt
    context_text = ""
    for doc, meta in ctx:
        context_text += f"[{meta.get('title')}] {doc}\n\n"

    prompt = f"""
You are IITB CampusBot. 
Use ONLY the context below. 
If context contains the answer, provide it exactly.
If not available, say "I don't have that information in the dataset."

CONTEXT:
{context_text}

QUESTION:
{question}

ANSWER:
"""

    answer = call_groq(prompt)
    return answer, ctx
