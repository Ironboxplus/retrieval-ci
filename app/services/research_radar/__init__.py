"""Module 4: Cross-modal research intelligence (Daily arXiv Radar, Code-to-Papers,
and OpenReview Pitfall Checker)."""
from app.services.research_radar.code_to_papers import match_code_to_papers
from app.services.research_radar.radar import (
    ResearchRadarService,
    get_research_radar_service,
    make_arxiv_radar_stage,
)
from app.services.research_radar.review_pitfalls import check_review_pitfalls

__all__ = [
    "ResearchRadarService",
    "check_review_pitfalls",
    "get_research_radar_service",
    "make_arxiv_radar_stage",
    "match_code_to_papers",
]
