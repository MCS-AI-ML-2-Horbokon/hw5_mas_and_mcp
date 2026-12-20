"""
Перевірки правил scenario-evals, джерел DOI/arXiv та безпечного завершення HITL.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langgraph.types import Command

from evals import evaluate
from trajectory_logger import TrajectoryLogger, TrajectoryStep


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
    logger = TrajectoryLogger()
    logger.steps = [
        TrajectoryStep(
            step_number=1,
            agent_name="research_agent",
            node_name="search_papers",
            output="",
            timestamp="",
            duration_ms=0,
        ),
        TrajectoryStep(
            step_number=1,
            agent_name="analysis_agent",
            node_name="get_paper_content",
            output="",
            timestamp="",
            duration_ms=0,
        ),
        TrajectoryStep(
            step_number=1,
            agent_name="writer_agent",
            node_name="save_review",
            output="",
            timestamp="",
            duration_ms=0,
        ),
    ]
    result = await evaluate(
        graph,
        logger,
        "hitl",
        "Підготуй рев’ю",
        {"search_papers", "get_paper_content", "save_review"},
    )
    assert result.passed is passed
    payload = result.model_dump(by_alias=True, exclude_unset=True)
    assert payload["pass"] is passed
    assert "passed" not in payload
    assert payload["expected_behavior"]["hitl"] is True
    decision = graph.ainvoke.call_args_list[1].args[0]
    assert isinstance(decision, Command)
    assert decision.resume == {"action": "reject"}
