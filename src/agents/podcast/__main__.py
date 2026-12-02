"""Dev runner: uv run python -m agents.podcast notes.txt article.md"""

# Must run before anything that calls an LLM (store.add() -> summarize()
# included) — same workaround serve.py uses for the network's SSL interception.
from netfree_unstrict_ssl import unstrict_ssl
unstrict_ssl()

from dotenv import load_dotenv
load_dotenv()  # ANTHROPIC_API_KEY / COHERE_API_KEY must be set before any model is built

import json
import sys
from pathlib import Path

from core.store import store
from agents.podcast.graph import build_podcast_graph

# Each CLI arg is a path to a text file; load it as a source so plan_topic
# has something to plan from (the store is in-memory, so a fresh process
# starts empty).
for arg in sys.argv[1:]:
    path = Path(arg)
    store.add(name=path.name, content=path.read_text(encoding="utf-8"))
    print(f"loaded source: {path.name}")

JOB_ID = "test"

# recursion_limit: one super-step per segment, so the default 25 is too tight.
# max_concurrency: caps parallel research branches to avoid rate limits.
config = {
    "recursion_limit": 60,
    "max_concurrency": 2,
    "run_name": "podcast-script",
    "metadata": {"job_id": JOB_ID},
}

# stream instead of invoke: yields the full state after every super-step,
# so progress shows live in the terminal (stderr isn't redirected to the file).
graph = build_podcast_graph()
result = {}
for result in graph.stream({"job_id": JOB_ID}, config, stream_mode="values"):
    if "current_segment" in result:
        print(f"wrote segment {result['current_segment']}/{len(result['lineup'])}", file=sys.stderr)

# brief and cast are validated Pydantic objects (TopicBrief, PodcastCast);
# model_dump() turns them into plain dicts so json.dumps can print them
# readably in Hebrew.
for key in ("brief", "cast"):
    print(f"--- {key} ---")
    print(json.dumps(result[key].model_dump(), indent=2, ensure_ascii=False))

# lineup is a list of LineupItem, so each item is dumped on its own.
print("--- lineup ---")
print(json.dumps([i.model_dump() for i in result["lineup"]], indent=2, ensure_ascii=False))
print("--- research ---")
for note in sorted(result.get("research", []), key=lambda n: n.item_index):
    print(json.dumps(note.model_dump(), indent=2, ensure_ascii=False))

print("--- script ---")
for turn in result.get("turns", []):
    print(f"[{turn.turn_index}] {turn.speaker_name}: {turn.text_he}")

# Rough duration estimate: ~130 spoken words per minute.
words = sum(len(turn.text_he.split()) for turn in result.get("turns", []))
print(f"--- {words} words ≈ {words / 130:.1f} minutes (target: {result['brief'].target_minutes}) ---")