import json
from pathlib import Path
from typing import Any, Dict


PROMPTS_FILE = Path(__file__).with_name("prompts.json")



def load_prompts() -> Dict[str, Any]:
    with PROMPTS_FILE.open("r", encoding="utf-8") as file:
        prompts = json.load(file)

    if "expert_prompts" not in prompts or not isinstance(prompts["expert_prompts"], dict):
        raise ValueError("prompts.json must contain an expert_prompts object")

    return prompts
