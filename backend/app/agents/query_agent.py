"""
Agentic query planners that decompose user requests into sub-queries.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class QueryPlanningAgent:
    """
    Agent responsible for breaking down a complex multi-part query into sub-queries.
    """
    name = "query_planner"

    async def decompose(self, query: str) -> list[str]:
        """
        Decompose a compound user query into a list of simpler sub-queries.

        Splits on common sentence conjunctions and punctuation marks (e.g., 'and', ',', ';').

        Args:
            query (str): The compound user query.

        Returns:
            list[str]: Simpler sub-queries to resolve.
        """
        logger.debug("Decomposing input query: '%s'", query)
        separators = [" and ", ",", ";"]
        sub_queries = [query]
        for separator in separators:
            split_queries: list[str] = []
            for sub_query in sub_queries:
                split_queries.extend([chunk.strip() for chunk in sub_query.split(separator) if chunk.strip()])
            sub_queries = split_queries
        
        logger.info("Query planning agent decomposed '%s' into: %s", query, sub_queries)
        return sub_queries or [query]
