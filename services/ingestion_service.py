import os
import asyncio
from git import Repo
from sentence_transformers import SentenceTransformer
from concurrent.futures import ThreadPoolExecutor


class Chunker:
    @staticmethod
    def split(content: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
        if not content:
            return []
        chunks = []
        start = 0
        while start < len(content):
            end = start + chunk_size
            chunks.append(content[start:end])
            if end >= len(content):
                break
            start += chunk_size - overlap
        return chunks


# Supported source file extensions for ingestion
SUPPORTED_EXTENSIONS = (
    ".py", ".js", ".ts", ".tsx", ".jsx", ".md",
    ".java", ".go", ".rs", ".rb", ".php", ".c", ".cpp", ".h",
    ".css", ".html", ".json", ".yaml", ".yml", ".toml",
    ".sh", ".bat", ".ps1", ".sql",
)


class IngestionService:
    def __init__(self, model_name: str, vector_store):
        self.model = SentenceTransformer(model_name)
        self.vstore = vector_store
        self.executor = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)

    async def process_repo(self, repo_url: str) -> None:
        """Clone a remote repo (if not already cloned) and ingest it."""
        repo_name = repo_url.split("/")[-1].replace(".git", "")
        clone_path = os.path.join("repos", repo_name)

        if not os.path.exists(clone_path):
            Repo.clone_from(repo_url, clone_path)

        await self._ingest_directory(repo_name, clone_path)

    async def process_local_repo(self, repo_name: str) -> None:
        """Ingest an already-cloned repo from the repos/ directory."""
        clone_path = os.path.join("repos", repo_name)
        if not os.path.exists(clone_path):
            raise FileNotFoundError(f"Repository folder not found: {clone_path}")

        await self._ingest_directory(repo_name, clone_path)

    async def _ingest_directory(self, repo_name: str, clone_path: str) -> None:
        """Core ingestion logic: walk directory, chunk files, compute embeddings."""
        # Clear old embeddings for this repo to avoid duplicates / stale data
        self.vstore.delete_repo(repo_name)

        all_docs = []
        loop = asyncio.get_running_loop()

        for root, _, filenames in os.walk(clone_path):
            # Skip hidden dirs and common non-source dirs
            if any(
                part.startswith(".") or part in ("__pycache__", "node_modules", ".git", "venv", ".venv", "dist", "build")
                for part in root.replace("\\", "/").split("/")
            ):
                continue

            for file in filenames:
                if file.endswith(SUPPORTED_EXTENSIONS):
                    full_path = os.path.join(root, file)
                    try:
                        with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                            content = f.read()

                        if not content.strip():
                            continue

                        chunks = Chunker.split(content)
                        for chunk in chunks:
                            embedding = await loop.run_in_executor(
                                self.executor, self.model.encode, chunk
                            )
                            all_docs.append(
                                {
                                    "path": full_path,
                                    "content": chunk,
                                    "embedding": embedding,
                                }
                            )
                    except Exception as e:
                        print(f"Error processing {full_path}: {e}")
                        continue

        self.vstore.add_documents(repo_name, all_docs)
        print(f"[Ingestion] {repo_name}: indexed {len(all_docs)} chunks")
