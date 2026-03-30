from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from git import Repo
from sentence_transformers import SentenceTransformer
import numpy as np
import requests

# ✅ Load model (one-time download ~80MB)
model = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ FIRST define app
app = FastAPI()

# ✅ THEN middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Global vector store for embeddings
vector_store = []

# ✅ THEN routes

@app.get("/")
async def root():
    return {"message": "Backend is working 🚀"}

@app.get("/api/test")
async def test():
    return {"status": "ok", "data": "Hello from FastAPI"}


# ✅ THEN models
class RepoRequest(BaseModel):
    repo_url: str


# ✅ THEN ingestion API
@app.post("/api/ingest")
async def ingest_repo(data: RepoRequest):
    global vector_store
    
    repo_url = data.repo_url

    repo_name = repo_url.split("/")[-1]
    clone_path = f"repos/{repo_name}"

    if not os.path.exists(clone_path):
        Repo.clone_from(repo_url, clone_path)

    embedding_data = []

    for root, dirs, filenames in os.walk(clone_path):
        for file in filenames:
            if file.endswith((".py", ".js", ".ts")):
                full_path = os.path.join(root, file)

                try:
                    with open(full_path, "r", encoding="utf-8") as f:
                        content = f.read()

                    snippet = content[:1000]

                    # 🔥 NEW: generate embedding
                    vector = model.encode(snippet).tolist()

                    embedding_data.append({
                        "path": full_path,
                        "content": snippet,
                        "embedding": vector  # show only first 5 numbers
                    })

                except Exception:
                    continue

    # ✅ Save embeddings globally
    vector_store = embedding_data

    return {
        "repo": repo_name,
        "total_files": len(embedding_data),
        "files": embedding_data[:2]  # show first 2 files as preview
    }


# ✅ Search API
class SearchRequest(BaseModel):
    query: str


@app.post("/api/search")
async def search_code(data: SearchRequest):
    query = data.query

    # convert query → embedding
    query_vector = model.encode(query)

    results = []

    for item in vector_store:
        code_vector = np.array(item["embedding"])

        # cosine similarity
        similarity = np.dot(query_vector, code_vector) / (
            np.linalg.norm(query_vector) * np.linalg.norm(code_vector)
        )

        results.append({
            "path": item["path"],
            "content": item["content"],
            "score": float(similarity)
        })

    # sort by best match
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return {
        "query": query,
        "results": results[:3]
    }


# ✅ Chat API with RAG
class ChatRequest(BaseModel):
    query: str


@app.post("/api/chat")
async def chat_with_repo(data: ChatRequest):
    query = data.query

    # 🔍 STEP 1: find relevant code (reuse your search logic)
    query_vector = model.encode(query)

    results = []

    for item in vector_store:
        code_vector = np.array(item["embedding"])

        similarity = np.dot(query_vector, code_vector) / (
            np.linalg.norm(query_vector) * np.linalg.norm(code_vector)
        )

        # ✅ IMPORTANT: include path in results
        results.append({
            "path": item["path"],   # ✅ important
            "content": item["content"],
            "score": similarity
        })

    results = sorted(results, key=lambda x: x["score"], reverse=True)

    # 🔥 take top 2 code chunks with updated context building
    top_results = results[:2]

    context = "\n\n".join([
        f"FILE: {r['path']}\n{r['content']}"
        for r in top_results
    ])

    # 🧠 STEP 2: send to LLM with context
    prompt = f"""
You are a strict codebase assistant.

ONLY use the code below.

DO NOT make up file paths.
DO NOT invent anything.

If answer exists:
- show FILE path exactly as given
- show exact code snippet

If not found:
- say "Not found in code"

Code:
{context}

Question:
{query}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3",
            "prompt": prompt,
            "stream": False
        }
    )

    result = response.json()

    return {
        "answer": result["response"]
    }