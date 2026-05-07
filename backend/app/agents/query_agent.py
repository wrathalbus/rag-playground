from __future__ import annotations


class QueryPlanningAgent:
    name = "query_planner"

    async def decompose(self, query: str) -> list[str]:
        separators = [" and ", ",", ";"]
        sub_queries = [query]
        for separator in separators:
            split_queries: list[str] = []
            for sub_query in sub_queries:
                split_queries.extend([chunk.strip() for chunk in sub_query.split(separator) if chunk.strip()])
            sub_queries = split_queries
        return sub_queries or [query]
