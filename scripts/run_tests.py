from __future__ import annotations

import os

from app.config import get_settings
from app.router import process_message


TEST_MESSAGES = [
    "how do i sort a list of objects in python?",
    "explain this sql query for me",
    "This paragraph sounds awkward, can you help me fix it?",
    "I'm preparing for a job interview, any tips?",
    "what's the average of these numbers: 12, 45, 23, 67, 34",
    "Help me make this better.",
    "I need to write a function that takes a user id and returns their profile, but also i need help with my resume.",
    "hey",
    "Can you write me a poem about clouds?",
    "Rewrite this sentence to be more professional.",
    "I'm not sure what to do with my career.",
    "what is a pivot table",
    "fxi thsi bug pls: for i in range(10) print(i)",
    "How do I structure a cover letter?",
    "My boss says my writing is too verbose.",
    "@code add retries to this API client",
    "@data summarize this dataset trend for leadership",
    "a",
]



def main() -> None:
    # Allow running this test harness without external API credentials.
    os.environ.setdefault("USE_MOCK_LLM", "true")
    settings = get_settings()

    print("Running prompt-router tests...\n")
    for idx, message in enumerate(TEST_MESSAGES, start=1):
        result = process_message(message, settings=settings)
        print(f"{idx:02d}. message={message}")
        print(f"    intent={result['intent']} confidence={result['confidence']:.2f}")
        print(f"    response={result['response']}\n")


if __name__ == "__main__":
    main()
