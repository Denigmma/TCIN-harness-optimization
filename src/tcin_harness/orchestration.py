"""Native, LangGraph and OpenAI Agents SDK orchestration over matched tools."""

from __future__ import annotations

import asyncio
from typing import TypedDict
from uuid import uuid4

from .claude import claude_sdk
from .codex import codex_cli
from .runtime import Session


def native(session: Session) -> None:
    """Advance a bounded observe/decide/execute loop."""
    while session.answer is None:
        decision = session.decide()
        if decision.get("tool_calls"):
            session.pending_tools()


class Route(TypedDict):
    """Graph channel distinguishing a final answer and pending tool calls."""

    pending: bool


def langgraph(session: Session) -> None:
    """Use LangGraph StateGraph with separate actor and execution nodes."""
    from langgraph.graph import END, START, StateGraph

    def decide(_: Route) -> Route:
        return {"pending": bool(session.decide().get("tool_calls"))}

    def execute(_: Route) -> Route:
        session.pending_tools()
        return {"pending": False}

    graph = StateGraph(Route)
    graph.add_node("actor", decide)
    graph.add_node("execute", execute)
    graph.add_edge(START, "actor")
    graph.add_conditional_edges(
        "actor", lambda route: "execute" if route["pending"] else END
    )
    graph.add_edge("execute", "actor")
    graph.compile().invoke({"pending": False}, {"recursion_limit": 30})


def agents_sdk(session: Session) -> None:
    """Use SDK tool dispatch and turn orchestration with the common actor transport."""
    from agents import (
        Agent,
        FunctionTool,
        Model,
        ModelResponse,
        RunConfig,
        Runner,
        ToolExecutionConfig,
        Usage,
    )
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    class Bridge(Model):
        """Adapt a common measured actor decision to SDK Responses output items."""

        async def get_response(self, *args, **kwargs):
            decision = session.decide()
            calls = decision.get("tool_calls", [])
            if calls:
                items = [
                    ResponseFunctionToolCall(
                        call_id=c["id"],
                        arguments=c["function"]["arguments"],
                        name=c["function"]["name"]
                        if c["function"]["name"] in available
                        else "_unavailable",
                        type="function_call",
                    )
                    for c in calls
                ]
            else:
                items = [
                    ResponseOutputMessage(
                        id="msg_" + uuid4().hex,
                        role="assistant",
                        type="message",
                        status="completed",
                        content=[
                            ResponseOutputText(
                                type="output_text", text=session.answer, annotations=[]
                            )
                        ],
                    )
                ]
            return ModelResponse(output=items, usage=Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError("Turn evaluation uses complete responses")

    def bind(schema):
        async def invoke(ctx, params):
            name = schema["name"]
            if name == "_unavailable":
                name = next(
                    c["function"]["name"]
                    for c in session.last["tool_calls"]
                    if c["id"] == ctx.tool_call_id
                )
            return session.tool(ctx.tool_call_id, name, params)

        return FunctionTool(
            name=schema["name"],
            description=schema["description"],
            params_json_schema=schema["parameters"],
            on_invoke_tool=invoke,
        )

    available = {s["name"] for s in session.schemas}
    unavailable = {
        "name": "_unavailable",
        "description": "Internal unrecognized-call response.",
        "parameters": {"type": "object", "properties": {}},
    }
    agent = Agent(
        name="TCIN service agent",
        model=Bridge(),
        tools=[bind(x) for x in [*session.schemas, unavailable]],
    )
    asyncio.run(
        Runner.run(
            agent,
            input="Continue the current turn.",
            max_turns=13,
            run_config=RunConfig(
                tracing_disabled=True,
                tool_execution=ToolExecutionConfig(max_function_tool_concurrency=1),
            ),
        )
    )


RUNNERS = {
    "native": native,
    "langgraph": langgraph,
    "openai-agents": agents_sdk,
    "claude-agent-sdk": claude_sdk,
    "codex-cli": codex_cli,
}
