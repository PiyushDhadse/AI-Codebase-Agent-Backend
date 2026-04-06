import os
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, List

from models.schemas import RepoRequest, SearchRequest, ChatRequest, LocalRepoRequest
from services.vector_service import VectorStore
from services.ingestion_service import IngestionService
from services.llm_service import LLMService

# --- Configuration ---
DATABASE_NAME = "vector_store.db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"

# --- Initialization ---
app = FastAPI(
    title="AI Codebase Agent API",
    version="3.0.0",
    docs_url="/api/docs"
)

vstore = VectorStore(DATABASE_NAME)
ingestion_service = IngestionService(EMBEDDING_MODEL, vstore)
llm_service = LLMService(OLLAMA_URL)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Routes ---

@app.get("/")
async def root() -> dict:
    return {"status": "online", "engine": "FastAPI v3.0 Modular-Core"}


@app.get("/api/repos")
async def get_repos() -> dict:
    """Return a list of locally available repos built from the repos/ directory and the vector store"""
    repos_dir = "repos"
    local_folders = []
    
    if os.path.exists(repos_dir):
        local_folders = [f for f in os.listdir(repos_dir) if os.path.isdir(os.path.join(repos_dir, f))]
        
    ingested_repos = vstore.get_repos()
    
    # Combine knowledge: it could be on disk but not ingested, or ingested but somehow deleted from disk.
    all_repos_status = []
    
    # Track which ones we've processed
    processed = set()
    
    for folder in local_folders:
        all_repos_status.append({
            "name": folder,
            "ingested": folder in ingested_repos,
            "on_disk": True
        })
        processed.add(folder)
        
    for ingested in ingested_repos:
        if ingested not in processed:
            all_repos_status.append({
                "name": ingested,
                "ingested": True,
                "on_disk": False
            })

    return {"repos": sorted(all_repos_status, key=lambda x: x["name"].lower())}


@app.post("/api/ingest")
async def ingest_repo(data: RepoRequest, background_tasks: BackgroundTasks) -> dict:
    """Clone a GitHub repo and ingest it asynchronously."""
    background_tasks.add_task(ingestion_service.process_repo, data.repo_url)
    return {"message": "Ingestion initiated", "repo": data.repo_url}


@app.post("/api/ingest-local")
async def ingest_local_repo(data: LocalRepoRequest, background_tasks: BackgroundTasks) -> dict:
    """Ingest a repo that already exists in the local 'repos' folder."""
    repo_name = data.repo_name
    clone_path = os.path.join("repos", repo_name)
    
    if not os.path.exists(clone_path):
        raise HTTPException(status_code=404, detail=f"Local repository '{repo_name}' not found.")
        
    background_tasks.add_task(ingestion_service.process_local_repo, data.repo_name)
    return {"message": f"Local ingestion initiated for {repo_name}", "repo": repo_name}


@app.post("/api/search")
async def search_code(data: SearchRequest) -> dict:
    """Vector search against the specified repo."""
    query_vector = ingestion_service.model.encode(data.query)
    results = vstore.search(query_vector, repo_name=data.repo_name)
    return {"query": data.query, "results": results}


@app.post("/api/chat")
async def chat_with_repo(data: ChatRequest) -> dict:
    """Chat with the LLM using retrieved context from the specified repo."""
    if not data.repo_name:
         raise HTTPException(status_code=400, detail="repo_name is required for chat")

    # 1. Retrieval (FILTERED BY REPO_NAME - CRITICAL FIX)
    query_vector = ingestion_service.model.encode(data.query)
    relevant_chunks = vstore.search(query_vector, repo_name=data.repo_name, top_k=7)
    
    context = "\n\n".join([f"FILE: {r['path']}\n{r['content']}" for r in relevant_chunks])
    
    # 2. Advanced Analysis
    answer = llm_service.generate_response(data.query, context, data.repo_name)
    
    return {"answer": answer, "sources": list(set([r["path"] for r in relevant_chunks]))}


@app.get("/api/file")
async def get_file_content(repo_name: str, file_path: str) -> dict:
    """Return the raw string content of a file."""
    # Ensure no path traversal
    if ".." in file_path:
        raise HTTPException(status_code=400, detail="Invalid file path")
        
    full_path = file_path
    
    # If the user passed a relative path, prefix with repos/repo_name
    if not full_path.startswith("repos/"):
        full_path = os.path.join("repos", repo_name, file_path)
        
    if not os.path.exists(full_path):
         raise HTTPException(status_code=404, detail="File not found")
         
    try:
         with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
             content = f.read()
         return {"content": content, "path": full_path}
    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tree")
async def get_repo_tree(repo_name: str = "", repo_url: str = "") -> dict:
    """Get the file tree for a repo (by name or original URL)."""
    if repo_url and not repo_name:
        repo_name = repo_url.split("/")[-1].replace(".git", "")
        
    clone_path = os.path.join("repos", repo_name)
    
    if not repo_name or not os.path.exists(clone_path):
        return {"tree": []}
    
    def build_tree(dir_path):
        tree = []
        try:
            items = os.listdir(dir_path)
        except Exception:
            return []
            
        for item in items:
            if item.startswith('.') or item == "__pycache__" or item == "node_modules": 
                continue
            
            full_path = os.path.join(dir_path, item)
            
            # Create a path relative to the repo root to return to the frontend
            rel_path = os.path.relpath(full_path, clone_path).replace("\\", "/")
            
            if os.path.isdir(full_path):
                tree.append({
                    "name": item,
                    "type": "folder",
                    "path": rel_path,
                    "children": build_tree(full_path)
                })
            else:
                tree.append({
                    "name": item,
                    "path": rel_path,
                    "full_path": full_path,
                    "type": "file"
                })
        
        # Sort folders first, then files
        tree.sort(key=lambda x: (x["type"] == "file", x["name"].lower()))
        return tree

    return {"tree": build_tree(clone_path)}