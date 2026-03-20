import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str
    openai_transport: str
    openai_timeout_seconds: float
    openai_max_retries: int
    confidence_threshold: float
    use_mock_llm: bool
    log_file: Path



def _to_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}



def get_settings() -> Settings:
    confidence_raw = os.getenv("CONFIDENCE_THRESHOLD", "0.7")
    try:
        threshold = float(confidence_raw)
    except ValueError:
        threshold = 0.7

    timeout_raw = os.getenv("OPENAI_TIMEOUT_SECONDS", "45")
    try:
        timeout_seconds = float(timeout_raw)
    except ValueError:
        timeout_seconds = 45.0

    retries_raw = os.getenv("OPENAI_MAX_RETRIES", "2")
    try:
        max_retries = int(retries_raw)
    except ValueError:
        max_retries = 2

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        openai_transport=os.getenv("OPENAI_TRANSPORT", "auto").strip().lower(),
        openai_timeout_seconds=max(1.0, timeout_seconds),
        openai_max_retries=max(0, max_retries),
        confidence_threshold=max(0.0, min(1.0, threshold)),
        use_mock_llm=_to_bool(os.getenv("USE_MOCK_LLM", "false")),
        log_file=Path(os.getenv("LOG_FILE", "route_log.jsonl")),
    )
