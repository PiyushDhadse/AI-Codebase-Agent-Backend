import requests
from fastapi import HTTPException

class LLMService:
    def __init__(self, ollama_url: str):
        self.ollama_url = ollama_url

    def generate_response(self, query: str, context: str) -> str:
        prompt = f"""You are a code analysis tool. Answer ONLY using the code context provided below. Do NOT hallucinate or invent code that is not in the context.

CONTEXT (actual code from the repository):
{context}

USER QUERY: {query}

RULES:
1. If the function/class the user asks about EXISTS in the context above, respond with EXACTLY this format:

## File Location
<full file path from the context>

## Code Snippet
```
<paste the exact relevant function/class from the context, nothing invented>
```

## What It Does
<1-2 sentences max explaining the purpose>

## Quick Improvements
- <one specific improvement>
- <one specific improvement>

2. If the function/class does NOT exist in the provided context, say exactly: "Function not found in the indexed chunks. Try re-ingesting the repo or rephrasing your query."

3. NEVER invent code. NEVER show code that is not in the CONTEXT above. NEVER add greetings or filler text.
"""

        try:
            response = requests.post(
                self.ollama_url,
                json={"model": "phi3", "prompt": prompt, "stream": False},
                timeout=30
            )
            response.raise_for_status()
            return response.json().get("response", "Internal AI processing issue.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ollama failure: {str(e)}")
