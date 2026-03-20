# LLM-Powered Prompt Router for Intent Classification

This project implements a **two-stage prompt routing service**:
1. `classify_intent(message)` makes a lightweight classifier LLM call and returns structured JSON (`intent`, `confidence`).
2. `route_and_respond(message, intent)` chooses a specialized expert persona and makes a second LLM call for the final response.

It supports five labels: `code`, `data`, `writing`, `career`, and `unclear`.

## Features

- Four distinct expert personas stored in a configurable prompt file.
- Strict JSON classifier output handling with graceful fallback for malformed responses.
- Confidence threshold routing guard (defaults to `0.7`).
- Manual override via message prefix (`@code`, `@data`, `@writing`, `@career`, `@unclear`).
- `unclear` intent path asks a clarification question instead of guessing.
- JSONL logging to `route_log.jsonl` with request + response observability.
- API mode (FastAPI) and CLI mode.
- Dockerized deployment with `docker-compose.yml`.

## Project Structure

- `app/prompts.json`: classifier prompt + expert persona prompts + clarification question.
- `app/router.py`: core orchestration (`classify_intent`, `route_and_respond`, logging, processing).
- `app/llm_client.py`: OpenAI client + deterministic mock fallback.
- `app/main.py`: FastAPI app and CLI entrypoint.
- `scripts/run_tests.py`: runs multiple test messages (18 total) and appends logs.

## Requirements

- Python 3.11+
- OpenAI API key for real model usage (optional in local test mode)

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure environment:

```bash
copy .env.example .env
```

Set values in `.env` as needed:

- `OPENAI_API_KEY=...`
- `OPENAI_MODEL=gpt-4o-mini`
- `OPENAI_TRANSPORT=auto` (`auto`, `sdk`, or `curl`)
- `OPENAI_TIMEOUT_SECONDS=45`
- `OPENAI_MAX_RETRIES=2`
- `CONFIDENCE_THRESHOLD=0.7`
- `USE_MOCK_LLM=false`
- `LOG_FILE=route_log.jsonl`

## Run API Service

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### API Usage

`POST /chat`

```json
{
  "message": "how do i sort a list of objects in python?"
}
```

Example response:

```json
{
  "intent": "code",
  "confidence": 0.92,
  "response": "..."
}
```

## Run CLI

Single message:

```bash
python -m app.main "How do I structure a cover letter?"
```

Interactive mode:

```bash
python -m app.main --interactive
```

## Test Harness

Runs 18 diverse messages (clear, ambiguous, typo-heavy, mixed intent, short text, manual override):

```bash
python scripts/run_tests.py
```

This defaults to mock LLM mode if `USE_MOCK_LLM` is unset, so tests work without API keys.

## Docker

Build and run:

```bash
docker compose up --build
```

Then call the API on `http://localhost:8000/chat`.

## Logging Format

Every request appends a JSON object (one line) to `route_log.jsonl` with:

- `intent`
- `confidence`
- `user_message`
- `final_response`
- `timestamp`

## Design Notes

- The classifier prompt is intentionally short and constrained for speed/cost.
- JSON parsing is defensive and defaults to:

```json
{ "intent": "unclear", "confidence": 0.0 }
```

when the classifier output is malformed.
- `unclear` never routes to an expert persona, and always returns a clarification question.
