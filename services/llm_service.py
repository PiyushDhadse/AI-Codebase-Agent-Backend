import os
import requests
import anthropic
from fastapi import HTTPException

SYSTEM_PROMPT = """You are a code analysis tool. Answer ONLY using the code context provided. Do NOT hallucinate or invent code that is not in the context.

RULES:
1. If the function/class the user asks about EXISTS in the context, respond with EXACTLY this format:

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

3. NEVER invent code. NEVER show code that is not in the CONTEXT. NEVER add greetings or filler text."""


class LLMService:
    def __init__(self, ollama_url: str):
        self.ollama_url = ollama_url
        
        # Claude API (primary) - Loaded from .env via os.environ
        self.claude_api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.claude_api_key:
            print("[LLMService] WARNING: ANTHROPIC_API_KEY not found in environment.")
            
        self.claude_client = anthropic.Anthropic(api_key=self.claude_api_key)

    def _call_claude(self, query: str, context: str) -> str:
        """Primary LLM: Claude API"""
        user_message = f"""CONTEXT (actual code from the repository):
{context}

USER QUERY: {query}"""

        response = self.claude_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": user_message}
            ]
        )
        return response.content[0].text

    def _call_ollama(self, query: str, context: str) -> str:
        """Fallback LLM: Local Ollama"""
        prompt = f"""{SYSTEM_PROMPT}

CONTEXT (actual code from the repository):
{context}

USER QUERY: {query}"""

        response = requests.post(
            self.ollama_url,
            json={"model": "phi3", "prompt": prompt, "stream": False},
            timeout=30
        )
        response.raise_for_status()
        return response.json().get("response", "Internal AI processing issue.")

    def generate_response(self, query: str, context: str) -> str:
        """Try Claude first, fall back to Ollama if Claude fails."""
        try:
            return self._call_claude(query, context)
        except Exception as claude_err:
            print(f"[LLMService] Claude failed: {claude_err}. Falling back to Ollama.")
            try:
                return self._call_ollama(query, context)
            except Exception as ollama_err:
                raise HTTPException(
                    status_code=500, 
                    detail=f"Both LLMs failed. Claude: {claude_err} | Ollama: {ollama_err}"
                )
