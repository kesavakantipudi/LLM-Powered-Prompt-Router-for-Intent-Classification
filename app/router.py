from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from app.config import Settings, get_settings
from app.llm_client import LLMClient, MockLLMClient, OpenAIClient
from app.prompts import load_prompts


DEFAULT_INTENT = {"intent": "unclear", "confidence": 0.0}
SUPPORTED_INTENTS = ["code", "data", "writing", "career", "unclear"]



def _extract_first_json_object(raw: str) -> Optional[str]:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    return raw[start : end + 1]



def _sanitize_classification(obj: Dict[str, Any]) -> Dict[str, Any]:
    intent = str(obj.get("intent", "unclear")).strip().lower()
    if intent not in SUPPORTED_INTENTS:
        intent = "unclear"

    confidence_raw = obj.get("confidence", 0.0)
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.0

    confidence = max(0.0, min(1.0, confidence))
    return {"intent": intent, "confidence": confidence}



def _parse_manual_override(message: str) -> tuple[Optional[str], str]:
    text = message.strip()
    if not text.startswith("@"):
        return None, message

    parts = text.split(maxsplit=1)
    label = parts[0][1:].lower()
    if label not in SUPPORTED_INTENTS:
        return None, message

    override_message = parts[1] if len(parts) > 1 else ""
    return label, override_message



def build_llm_client(settings: Settings) -> LLMClient:
    if settings.use_mock_llm or not settings.openai_api_key:
        return MockLLMClient()
    return OpenAIClient(
        api_key=settings.openai_api_key,
        timeout_seconds=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
        transport=settings.openai_transport,
    )



def classify_intent(message: str, llm: LLMClient, model: str, prompts: Dict[str, Any]) -> Dict[str, Any]:
    raw_response = llm.chat(
        system_prompt=prompts["classifier_prompt"],
        user_message=message,
        model=model,
        temperature=0.0,
    )

    try:
        candidate = _extract_first_json_object(raw_response)
        if candidate is None:
            return DEFAULT_INTENT.copy()
        parsed = json.loads(candidate)
        if not isinstance(parsed, dict):
            return DEFAULT_INTENT.copy()
        return _sanitize_classification(parsed)
    except (json.JSONDecodeError, TypeError, ValueError):
        return DEFAULT_INTENT.copy()



def route_and_respond(message: str, intent: Dict[str, Any], llm: LLMClient, model: str, prompts: Dict[str, Any]) -> str:
    label = str(intent.get("intent", "unclear")).lower()

    if label == "unclear":
        return str(prompts["clarification_question"])

    persona_prompt = prompts["expert_prompts"].get(label)
    if not persona_prompt:
        return str(prompts["clarification_question"])

    try:
        return llm.chat(
            system_prompt=persona_prompt,
            user_message=message,
            model=model,
            temperature=0.2,
        )
    except Exception:
        return "I hit an upstream LLM timeout while processing your request. Please retry in a moment."



def append_route_log(log_file: Path, user_message: str, intent: Dict[str, Any], final_response: str) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "intent": intent.get("intent", "unclear"),
        "confidence": float(intent.get("confidence", 0.0)),
        "user_message": user_message,
        "final_response": final_response,
    }

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=True) + "\n")



def process_message(message: str, settings: Optional[Settings] = None) -> Dict[str, Any]:
    settings = settings or get_settings()
    prompts = load_prompts()
    llm = build_llm_client(settings)

    override_intent, cleaned_message = _parse_manual_override(message)

    if override_intent is not None:
        intent = {"intent": override_intent, "confidence": 1.0}
    else:
        try:
            intent = classify_intent(cleaned_message, llm=llm, model=settings.openai_model, prompts=prompts)
        except Exception:
            intent = DEFAULT_INTENT.copy()
            final_response = (
                "I could not reach the LLM provider for intent classification. "
                "Please check API quota, billing, and network connectivity, then retry."
            )
            append_route_log(settings.log_file, user_message=message, intent=intent, final_response=final_response)
            return {
                "intent": intent["intent"],
                "confidence": float(intent["confidence"]),
                "response": final_response,
            }

        if intent["intent"] != "unclear" and intent["confidence"] < settings.confidence_threshold:
            intent = DEFAULT_INTENT.copy()

    final_response = route_and_respond(
        message=cleaned_message,
        intent=intent,
        llm=llm,
        model=settings.openai_model,
        prompts=prompts,
    )

    append_route_log(settings.log_file, user_message=message, intent=intent, final_response=final_response)

    return {
        "intent": intent["intent"],
        "confidence": float(intent["confidence"]),
        "response": final_response,
    }
