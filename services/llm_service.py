import requests
from fastapi import HTTPException
from .prompts import PromptRegistry


class LLMService:
    def __init__(self, ollama_url: str):
        self.ollama_url = ollama_url

    def generate_response(self, query: str, context: str, repo_name: str = "") -> str:
        """Select the best prompt template and call the LLM."""
        prompt = PromptRegistry.format_prompt(query, context, repo_name)

        try:
            response = requests.post(
                self.ollama_url,
                json={"model": "phi3", "prompt": prompt, "stream": False},
                timeout=120,
            )
            response.raise_for_status()
            return response.json().get("response", "Internal AI processing issue.")
        except requests.exceptions.Timeout:
            raise HTTPException(
                status_code=504,
                detail="LLM request timed out. The model may be overloaded.",
            )
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Ollama failure: {str(e)}"
            )
