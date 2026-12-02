import operator
from typing import Annotated, List, TypedDict

from agents.podcast.schemas import DialogueTurn, LineupItem, ResearchNote, TopicBrief, PodcastCast 


class PodcastState(TypedDict, total=False):
    # input
    job_id: str
    # step 1 — plan_topic
    source_overview: str
    brief: TopicBrief
    # step 2 — design_personas
    cast: PodcastCast
    # step 3 — plan_lineup
    lineup: List[LineupItem]
    # step 4 — gather_context (parallel; reducer merges branches)
    research: Annotated[list[ResearchNote], operator.add]
    # step 5 — write_segment (sequential loop)
    current_segment: int
    turns: list[DialogueTurn]
    running_summary:str

class GatherInput(TypedDict):
    item: LineupItem
    brief: TopicBrief
    
