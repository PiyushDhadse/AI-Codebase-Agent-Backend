from pydantic import BaseModel


class RepoRequest(BaseModel):
    repo_url: str


class LocalRepoRequest(BaseModel):
    repo_name: str


class SearchRequest(BaseModel):
    query: str
    repo_name: str | None = None


class ChatRequest(BaseModel):
    query: str
    repo_name: str


class FileRequest(BaseModel):
    repo_name: str
    file_path: str
