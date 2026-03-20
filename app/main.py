from __future__ import annotations

import argparse

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.router import process_message


app = FastAPI(title="LLM Prompt Router", version="1.0.0")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    intent: str
    confidence: float
    response: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    result = process_message(payload.message)
    return ChatResponse(**result)



def run_cli() -> None:
    parser = argparse.ArgumentParser(description="LLM-powered prompt router CLI")
    parser.add_argument("message", nargs="?", help="User message to process")
    parser.add_argument("--interactive", action="store_true", help="Start interactive chat loop")
    args = parser.parse_args()

    if args.interactive:
        while True:
            message = input("You> ").strip()
            if message.lower() in {"exit", "quit"}:
                break
            result = process_message(message)
            print(f"Intent: {result['intent']} ({result['confidence']:.2f})")
            print(f"Assistant: {result['response']}\n")
        return

    if not args.message:
        parser.error("Provide a message or use --interactive")

    result = process_message(args.message)
    print(f"Intent: {result['intent']} ({result['confidence']:.2f})")
    print(result["response"])


if __name__ == "__main__":
    run_cli()
