from langchain.chat_models import init_chat_model
from functools import lru_cache
# max_tokens is per role: it's a ceiling on output, not a cost — you pay only
# for what the model actually writes. The lineup is the longest output in the
# pipeline (many items, Hebrew is token-heavy), so planning gets a high ceiling.
MODELS = {
    # The 5.x models reject `temperature` (deprecated) — don't add it back.
    "context": {"model": "claude-haiku-5-5", "max_tokens": 6000},
    "planning": {"model": "claude-haiku-5-5", "max_tokens": 8000},
    "writing": {"model": "claude-sonnet-5-5", "max_tokens": 8000},
    "critique": {"model": "claude-haiku-5-5", "max_tokens": 4000},
}

@lru_cache
def get_model(role:str):
    return init_chat_model(
        **MODELS[role],
        timeout=90,
        max_retries=6,
        disable_streaming=True,
        )
