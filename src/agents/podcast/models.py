from langchain.chat_models import init_chat_model
from functools import lru_cache
# max_tokens is per role: it's a ceiling on output, not a cost — you pay only
# for what the model actually writes. The lineup is the longest output in the
# pipeline (many items, Hebrew is token-heavy), so planning gets a high ceiling.
MODELS = {
    "context": {"model": "claude-haiku-4-5", "temperature": 0.3, "max_tokens": 2500},
    "planning": {"model": "claude-haiku-4-5", "temperature": 0.7, "max_tokens": 8000},
    "writing": {"model": "claude-sonnet-4-6", "temperature": 0.7, "max_tokens": 4000},
    "critique": {"model": "claude-haiku-4-5", "temperature": 0.5, "max_tokens": 2500},
}

@lru_cache
def get_model(role:str):
    return init_chat_model(
        **MODELS[role],
        timeout=90,
        max_retries=6,
        disable_streaming=True,
        )
