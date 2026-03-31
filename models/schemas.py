from pydantic import BaseModel

class RepoRequest(BaseModel):
    repo_url: str

class SearchRequest(BaseModel):
    query: str

class ChatRequest(BaseModel):
    query: str
