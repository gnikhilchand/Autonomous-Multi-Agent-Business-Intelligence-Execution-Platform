"""
MCP Client Adapter for consuming BI tools standardized over Model Context Protocol.

Supports three transport modes:
- `inprocess` (default): Dispatches through `mcp_server.bi_tools.mcp.call_tool`
- `stdio`: Connects over stdio subprocess to `python -m mcp_server.bi_tools`
- `standalone`: Direct Python fallback for isolated unit testing
"""
from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, List, Optional

from config.settings import settings
from mcp_server.bi_tools import (
    execute_query_business_metrics,
    execute_retrieve_bi_context,
    mcp as local_mcp_server,
)
from src.models import (
    QueryBusinessMetricsInput,
    QueryBusinessMetricsOutput,
    RetrieveBIContextInput,
    RetrieveBIContextOutput,
)

logger = logging.getLogger(__name__)


class MCPToolClient:
    """Adapter that routes agent tool calls through the MCP tool boundary."""

    def __init__(self, transport: Optional[str] = None):
        self.transport = (transport or settings.MCP.get("transport", "inprocess")).lower()
        self.tool_call_count: int = 0
        self.tool_usage: Dict[str, int] = {}

    def _record_call(self, tool_name: str) -> None:
        self.tool_call_count += 1
        self.tool_usage[tool_name] = self.tool_usage.get(tool_name, 0) + 1

    async def list_tools(self) -> List[Dict[str, Any]]:
        """List available tools registered on the MCP server."""
        if self.transport == "stdio":
            try:
                from mcp import ClientSession
                from mcp.client.stdio import StdioServerParameters, stdio_client

                server_params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", settings.MCP.get("server_module", "mcp_server.bi_tools")],
                )
                async with stdio_client(server_params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools_resp = await session.list_tools()
                        return [
                            {"name": t.name, "description": t.description}
                            for t in tools_resp.tools
                        ]
            except Exception as exc:
                logger.warning("MCP stdio list_tools failed (%s); falling back to inprocess.", exc)

        tools = await local_mcp_server.list_tools()
        return [{"name": t.name, "description": t.description} for t in tools]

    def _extract_payload(self, result: Any) -> Dict[str, Any]:
        """Extract JSON/dict payload from an MCP CallToolResult."""
        structured = getattr(result, "structured_content", None) or getattr(
            result, "structuredContent", None
        )
        if isinstance(structured, dict):
            return structured

        content_items = getattr(result, "content", None) or []
        for item in content_items:
            text = getattr(item, "text", None)
            if text:
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    pass
        raise ValueError("Unable to extract structured JSON payload from MCP CallToolResult.")

    async def _call_mcp_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke an MCP tool using the configured transport with clean fallback."""
        self._record_call(name)

        if self.transport == "standalone":
            return self._call_standalone(name, arguments)

        if self.transport == "stdio":
            try:
                from mcp import ClientSession
                from mcp.client.stdio import StdioServerParameters, stdio_client

                server_params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", settings.MCP.get("server_module", "mcp_server.bi_tools")],
                )
                async with stdio_client(server_params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        result = await session.call_tool(name, arguments)
                        return self._extract_payload(result)
            except Exception as exc:
                logger.warning("MCP stdio call_tool(%s) failed (%s); falling back to inprocess.", name, exc)

        try:
            result = await local_mcp_server.call_tool(name, arguments)
            return self._extract_payload(result)
        except Exception as exc:
            logger.warning(
                "MCP inprocess call_tool(%s) failed (%s); falling back to standalone.",
                name,
                exc,
            )
            return self._call_standalone(name, arguments)

    def _call_standalone(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Direct in-memory standalone fallback for isolated unit-test environments."""
        if name == "query_business_metrics":
            return execute_query_business_metrics(**arguments).model_dump()
        if name == "retrieve_bi_context":
            return execute_retrieve_bi_context(**arguments).model_dump()
        raise ValueError(f"Unknown MCP BI tool: {name}")

    async def query_business_metrics(
        self, sql: str, max_rows: int = 50
    ) -> QueryBusinessMetricsOutput:
        """Validate input, call MCP `query_business_metrics`, and return structured output."""
        try:
            validated = QueryBusinessMetricsInput(sql=sql, max_rows=max_rows)
        except Exception as exc:
            return QueryBusinessMetricsOutput(success=False, error=f"Schema validation error: {exc}")

        payload = await self._call_mcp_tool(
            "query_business_metrics", validated.model_dump()
        )
        return QueryBusinessMetricsOutput.model_validate(payload)

    async def retrieve_bi_context(
        self,
        query: str,
        top_k: int = 5,
        workflow_id: Optional[str] = None,
        mode: str = "hybrid",
        use_reranker: Optional[bool] = None,
    ) -> RetrieveBIContextOutput:
        """Validate input, call MCP `retrieve_bi_context`, and return structured output."""
        try:
            validated = RetrieveBIContextInput(
                query=query,
                top_k=top_k,
                workflow_id=workflow_id,
                mode=mode,  # type: ignore[arg-type]
                use_reranker=use_reranker,
            )
        except Exception as exc:
            return RetrieveBIContextOutput(
                success=False,
                query=query,
                error=f"Schema validation error: {exc}",
            )

        payload = await self._call_mcp_tool(
            "retrieve_bi_context", validated.model_dump()
        )
        return RetrieveBIContextOutput.model_validate(payload)


mcp_client = MCPToolClient()
