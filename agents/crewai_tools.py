"""
Адаптація native MCP-інструментів CrewAI до спільних перевірок прав та аргументів.
"""

import asyncio

from crewai import Agent
from crewai.tools import BaseTool
from crewai.tools.mcp_native_tool import MCPNativeTool
from crewai.tools.mcp_tool_wrapper import MCPToolWrapper
from pydantic import BaseModel, Field, JsonValue, create_model, field_validator

from common import call_tool
from domain import AgentRole, ToolName
from guardrails import ALLOWLIST, SCHEMAS


class MCPTool(BaseTool):
    role_name: str
    args_schema: type[BaseModel]
    original: BaseTool | None = Field(default=None, exclude=True)

    @field_validator("args_schema")
    @classmethod
    def accept_crew_metadata(cls, schema):
        # CrewAI додає службові метадані; до MCP вони не передаються.
        return create_model(
            f"Crew{schema.__name__}",
            __base__=schema,
            security_context=(dict, Field(default_factory=dict, exclude=True)),
        )

    def _run(self, **kwargs: JsonValue) -> str:
        original = self.original

        async def invoke(arguments: dict[str, JsonValue]) -> object:
            """
            Виконує синхронний native tool у worker-потоці.
            """
            assert original is not None
            return await asyncio.to_thread(original.run, **arguments)

        return asyncio.run(
            call_tool(
                self.role_name,
                self.name,
                kwargs,
                invoke=invoke if self.original else None,
            )
        )


class ResearchAgent(Agent):
    def get_mcp_tools(self, mcps) -> list[BaseTool]:
        # Native mcps завантажує tools; спільний executor додає runtime-перевірки.
        return [
            MCPTool(
                name=tool.original_tool_name,
                description=tool.description,
                role_name=self.role,
                args_schema=SCHEMAS[ToolName(tool.original_tool_name)],
                original=tool,
            )
            for tool in super().get_mcp_tools(mcps)
            if isinstance(tool, (MCPNativeTool, MCPToolWrapper))
            and tool.original_tool_name in ALLOWLIST[AgentRole(self.role)]
        ]
