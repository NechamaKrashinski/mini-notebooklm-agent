from agents.podcast.format_utils import format_cast
from agents.podcast.prompts import DESIGN_PERSONAS_SYSTEM, DESIGN_PERSONAS_USER, PLAN_LINEUP_SYSTEM, PLAN_LINEUP_USER, PLAN_TOPIC_SYSTEM, PLAN_TOPIC_USER
from agents.podcast.schemas import Lineup, PodcastCast, TopicBrief
from agents.podcast.state import PodcastState
from core.store import store
from agents.podcast.models import get_model
from core.sources import build_sources_overview


def plan_topic(state: PodcastState) -> dict:
    overview = build_sources_overview(store=store)
    if not overview:
        raise ValueError("No Sources Please add Sources")
    llm = get_model("planning").with_structured_output(TopicBrief, method="json_schema")
    brief = llm.invoke([
        {"role": "system", "content": PLAN_TOPIC_SYSTEM},
        {"role": "user", "content": PLAN_TOPIC_USER.format(source_overview=overview)}
    ])
    return {"source_overview": overview, "brief": brief}

def design_personas(state: PodcastState) -> dict:
    brief = state["brief"]

    llm = get_model("planning").with_structured_output(PodcastCast, method="json_schema")
    cast = llm.invoke([
        {"role": "system", "content": DESIGN_PERSONAS_SYSTEM},
        {"role": "user", "content": DESIGN_PERSONAS_USER.format(topic=brief.topic,angle=brief.angle,target_minutes=brief.target_minutes,arc_beats ="\n".join(brief.arc_beats))}
    ])
    return {"cast": cast} 

def plan_lineup(state: PodcastState) -> dict:
    brief = state["brief"]

    llm = get_model("planning").with_structured_output(Lineup, method="json_schema")
    lineup = llm.invoke([
        {"role": "system", "content": PLAN_LINEUP_SYSTEM},
        {"role": "user", "content": PLAN_LINEUP_USER.format(topic=brief.topic,angle=brief.angle,target_minutes=brief.target_minutes,arc_beats ="\n".join(brief.arc_beats), cast=format_cast(state["cast"]))}
    ])

    items = [
        item.model_copy(update={"index": i})
        for i, item in enumerate(lineup.items)
    ]

    # Every real question needs at least one query; the prompt alone doesn't guarantee it.
    for i, item in enumerate(items):
        if item.section in ("opening", "outro"):
            continue
        if not item.search_queries:
            items[i] = item.model_copy(update={"search_queries": [item.question]})

    return {"lineup": items} 