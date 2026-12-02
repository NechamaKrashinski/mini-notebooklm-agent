from langchain.chat_models import init_chat_model
from functools import lru_cache
MODELS = {
    # The 5.x models reject `temperature` (deprecated) — don't add it back.
    "planning": {"model": "claude-haiku-5-5"},
    "writing": {"model": "claude-sonnet-5-5"},
    "critique": {"model": "claude-haiku-5-5"},
}

@lru_cache
def get_model(role:str):
    return init_chat_model(
        **MODELS[role],
        timeout=90,max_tokens=2500,
        max_retries=6,
        disable_streaming=True,
        )
