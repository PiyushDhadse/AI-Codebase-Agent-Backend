import sqlite3
import numpy as np


class VectorStore:
    def __init__(self, db_path: str = "vector_store.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_name TEXT,
                    file_path TEXT,
                    content TEXT,
                    embedding BLOB
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_repo_name ON embeddings(repo_name)"
            )
            conn.commit()

    def add_documents(self, repo_name: str, docs: list[dict]) -> None:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            data = [
                (
                    repo_name,
                    doc["path"],
                    doc["content"],
                    np.array(doc["embedding"], dtype=np.float32).tobytes(),
                )
                for doc in docs
            ]
            cursor.executemany(
                "INSERT INTO embeddings (repo_name, file_path, content, embedding) VALUES (?, ?, ?, ?)",
                data,
            )
            conn.commit()

    def delete_repo(self, repo_name: str) -> int:
        """Delete all embeddings for a given repo. Returns rows deleted."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM embeddings WHERE repo_name = ?", (repo_name,)
            )
            conn.commit()
            return cursor.rowcount

    def get_repos(self) -> list[str]:
        """Return distinct repo names that have been ingested into the store."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT repo_name FROM embeddings")
            return [row[0] for row in cursor.fetchall()]

    def search(
        self,
        query_vector: np.ndarray,
        repo_name: str | None = None,
        top_k: int = 3,
    ) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            if repo_name:
                cursor.execute(
                    "SELECT file_path, content, embedding FROM embeddings WHERE repo_name = ?",
                    (repo_name,),
                )
            else:
                cursor.execute(
                    "SELECT file_path, content, embedding FROM embeddings"
                )

            rows = cursor.fetchall()
            results = []
            for path, content, emb_blob in rows:
                emb = np.frombuffer(emb_blob, dtype=np.float32)
                norm_product = (
                    np.linalg.norm(query_vector) * np.linalg.norm(emb) + 1e-9
                )
                similarity = np.dot(query_vector, emb) / norm_product
                results.append(
                    {"path": path, "content": content, "score": float(similarity)}
                )

            return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
