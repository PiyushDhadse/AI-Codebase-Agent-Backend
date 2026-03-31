import os
from dotenv import load_dotenv
load_dotenv() # Load env vars from .env file

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from models.schemas import RepoRequest, SearchRequest, ChatRequest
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
    version="2.5.0",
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
    return {"status": "online", "engine": "FastAPI v2.5 Modular-Core"}

@app.post("/api/ingest")
async def ingest_repo(data: RepoRequest, background_tasks: BackgroundTasks) -> dict:
    background_tasks.add_task(ingestion_service.process_repo, data.repo_url)
    return {"message": "Ingestion initiated", "repo": data.repo_url}

@app.post("/api/search")
async def search_code(data: SearchRequest) -> dict:
    query_vector = ingestion_service.model.encode(data.query)
    results = vstore.search(query_vector)
    return {"query": data.query, "results": results}

@app.post("/api/chat")
async def chat_with_repo(data: ChatRequest) -> dict:
    # 1. Retrieval
    query_vector = ingestion_service.model.encode(data.query)
    relevant_chunks = vstore.search(query_vector, top_k=5)
    
    context = "\n\n".join([f"FILE: {r['path']}\n{r['content']}" for r in relevant_chunks])
    
    # 2. Advanced Analysis (Logic moved to LLMService)
    answer = llm_service.generate_response(data.query, context)
    
    return {"answer": answer, "sources": [r["path"] for r in relevant_chunks]}

@app.get("/api/tree")
async def get_repo_tree(repo_url: str) -> dict:
    repo_name = repo_url.split("/")[-1].replace(".git", "")
    clone_path = os.path.join("repos", repo_name)
    
    if not repo_url or not os.path.exists(clone_path):
        return {"tree": []}
    
    def build_tree(dir_path):
        tree = []
        try:
            items = os.listdir(dir_path)
        except Exception:
            return []
            
        for item in items:
            if item.startswith('.') or item == "__pycache__": 
                continue
            
            full_path = os.path.join(dir_path, item)
            if os.path.isdir(full_path):
                tree.append({
                    "name": item,
                    "type": "folder",
                    "children": build_tree(full_path)
                })
            else:
                tree.append({
                    "name": item,
                    "type": "file"
                })
        
        # Sort folders first, then files
        tree.sort(key=lambda x: (x["type"] == "file", x["name"].lower()))
        return tree

    return {"tree": build_tree(clone_path)}