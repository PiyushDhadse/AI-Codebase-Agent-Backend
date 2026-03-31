import os
import asyncio
from git import Repo
from sentence_transformers import SentenceTransformer
from concurrent.futures import ThreadPoolExecutor

class Chunker:
    @staticmethod
    def split(content: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
        if not content: return []
        chunks = []
        start = 0
        while start < len(content):
            end = start + chunk_size
            chunks.append(content[start:end])
            if end >= len(content): break
            start += chunk_size - overlap
        return chunks

class IngestionService:
    def __init__(self, model_name: str, vector_store):
        self.model = SentenceTransformer(model_name)
        self.vstore = vector_store
        self.executor = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)

    async def process_repo(self, repo_url: str) -> None:
        repo_name = repo_url.split("/")[-1].replace(".git", "")
        clone_path = os.path.join("repos", repo_name)

        if not os.path.exists(clone_path):
            Repo.clone_from(repo_url, clone_path)

        all_docs = []
        loop = asyncio.get_running_loop()

        for root, _, filenames in os.walk(clone_path):
            for file in filenames:
                if file.endswith((".py", ".js", ".ts", ".tsx", ".jsx", ".md")):
                    full_path = os.path.join(root, file)
                    try:
                        with open(full_path, "r", encoding="utf-8") as f:
                            content = f.read()
                        
                        chunks = Chunker.split(content)
                        for chunk in chunks:
                            embedding = await loop.run_in_executor(self.executor, self.model.encode, chunk)
                            all_docs.append({
                                "path": full_path,
                                "content": chunk,
                                "embedding": embedding
                            })
                    except Exception as e:
                        print(f"Error processing {full_path}: {e}")
                        continue

        self.vstore.add_documents(repo_name, all_docs)
