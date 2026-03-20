from __future__ import annotations

import json
import re
import subprocess
from typing import Protocol

from openai import OpenAI


class LLMClient(Protocol):
    def chat(self, system_prompt: str, user_message: str, model: str, temperature: float = 0.0) -> str:
        ...


class OpenAIClient:
    def __init__(
        self,
        api_key: str,
        timeout_seconds: float,
        max_retries: int,
        transport: str = "auto",
    ) -> None:
        self._api_key = api_key
        self._transport = transport
        self._client = OpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    def chat(self, system_prompt: str, user_message: str, model: str, temperature: float = 0.0) -> str:
        if self._transport == "curl":
            return self._chat_via_curl(system_prompt, user_message, model, temperature)

        try:
            response = self._client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )
            return response.choices[0].message.content or ""
        except Exception:
            if self._transport == "auto":
                return self._chat_via_curl(system_prompt, user_message, model, temperature)
            raise

    def _chat_via_curl(self, system_prompt: str, user_message: str, model: str, temperature: float) -> str:
        payload = json.dumps(
            {
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            },
            ensure_ascii=True,
        )

        cmd = [
            "curl",
            "-sS",
            "https://api.openai.com/v1/chat/completions",
            "-H",
            f"Authorization: Bearer {self._api_key}",
            "-H",
            "Content-Type: application/json",
            "-d",
            payload,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"curl failed: {result.stderr.strip()}")

        body = result.stdout.strip()
        if not body:
            raise RuntimeError("empty response from OpenAI")

        parsed = json.loads(body)
        if "error" in parsed:
            message = str(parsed["error"].get("message", "unknown OpenAI error"))
            raise RuntimeError(message)

        return str(parsed["choices"][0]["message"]["content"])


class MockLLMClient:
    """Deterministic fallback for local testing without API keys."""

    def chat(self, system_prompt: str, user_message: str, model: str, temperature: float = 0.0) -> str:
        text = user_message.lower().strip()
        if "classify" in system_prompt.lower() or "intent classifier" in system_prompt.lower():
            intent, confidence = self._classify(text)
            return f'{{"intent": "{intent}", "confidence": {confidence}}}'

        if "senior software engineer" in system_prompt.lower():
            return "To help effectively, share the language and constraints. If this is Python, I can provide a robust implementation with validation and error handling."
        if "data analyst" in system_prompt.lower():
            return "I would start with summary statistics (mean, median, variance), then check distribution and outliers. A histogram plus box plot would be appropriate first visuals."
        if "writing coach" in system_prompt.lower():
            return "Your draft likely needs tighter phrasing and clearer transitions. Focus on reducing filler words and replacing passive constructions with active verbs."
        if "career advisor" in system_prompt.lower():
            return "What role are you targeting, what is your current experience level, and what timeline are you working with? I can then give a concrete weekly plan."

        return "Please clarify your request."

    def _classify(self, text: str) -> tuple[str, float]:
        if any(token in text for token in ["python", "sql", "bug", "function", "code", "api"]):
            return "code", 0.92
        if any(token in text for token in ["average", "dataset", "data", "pivot", "distribution", "correlation"]):
            return "data", 0.9
        if any(token in text for token in ["paragraph", "rewrite", "sentence", "verbose", "writing", "tone"]):
            return "writing", 0.88
        if any(token in text for token in ["resume", "career", "interview", "job", "cover letter"]):
            return "career", 0.86
        if len(re.findall(r"[a-z]", text)) < 3:
            return "unclear", 0.1
        return "unclear", 0.45
