from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langgraph.types import Command

from evals import evaluate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source, passed",
    [
        ("https://arxiv.org/abs/1908.11512", True),
        ("https://doi.org/10.1145/3357384.3357879", True),
        ("Без джерела", False),
    ],
)
async def test_review_eval_accepts_arxiv_and_doi_sources(source, passed):
    graph = SimpleNamespace(
        ainvoke=AsyncMock(
            side_effect=[
                {
                    "__interrupt__": [
                        SimpleNamespace(value={"content": "Огляд. " + source})
                    ]
                },
                {"publication": "Публікацію відхилено"},
            ]
        )
    )
    logger = SimpleNamespace(
        steps=[
            {"agent_name": "research_agent", "node_name": "search_papers"},
            {"agent_name": "analysis_agent", "node_name": "get_paper_content"},
            {"agent_name": "writer_agent", "node_name": "save_review"},
        ],
        usage={},
    )
    result = await evaluate(
        graph,
        logger,
        "hitl",
        "Підготуй рев’ю",
        {"search_papers", "get_paper_content", "save_review"},
    )
    assert result["pass"] is passed
    decision = graph.ainvoke.call_args_list[1].args[0]
    assert isinstance(decision, Command)
    assert decision.resume == {"action": "reject"}
