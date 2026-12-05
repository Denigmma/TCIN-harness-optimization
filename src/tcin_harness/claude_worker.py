"""Run Anthropic's SDK in a child that receives only a temporary home and loopback token."""

import asyncio
import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen


async def run(spec):
    """Expose exactly the current catalogue as in-process SDK MCP tools."""
    import claude_agent_sdk as sdk

    def bind(schema):
        @sdk.tool(schema["name"], schema["description"], schema["parameters"])
        async def invoke(arguments):
            body = json.dumps({"name": schema["name"], "arguments": arguments}).encode()
            request = Request(
                spec["endpoint"] + "/tcin/tool",
                data=body,
                headers={
                    "Authorization": "Bearer " + spec["nonce"],
                    "Content-Type": "application/json",
                },
            )

            def send():
                with urlopen(request, timeout=160) as result:
                    return result.read().decode()

            text = await asyncio.to_thread(send)
            return {"content": [{"type": "text", "text": text}]}

        return invoke

    tools = [bind(schema) for schema in spec["schemas"]]
    names = ["mcp__tcin__" + schema["name"] for schema in spec["schemas"]]

    async def deny_other(tool_name, arguments, _context):
        if tool_name in names:
            return sdk.PermissionResultAllow(updated_input=arguments)
        return sdk.PermissionResultDeny(
            message="Tool is outside this benchmark catalogue"
        )

    options = sdk.ClaudeAgentOptions(
        tools=[],
        verbatim_prompts=True,
        allowed_tools=names,
        permission_mode="dontAsk",
        can_use_tool=deny_other,
        cwd=Path.cwd(),
        setting_sources=[],
        plugins=[],
        skills=[],
        agents={},
        strict_mcp_config=True,
        mcp_servers={"tcin": sdk.create_sdk_mcp_server("tcin", tools=tools)},
        system_prompt=spec["system"],
        model=spec["model"],
        max_turns=spec["max_turns"],
        thinking={"type": "disabled"}
        if spec["disable_cli_thinking"]
        else {"type": "adaptive"},
        extra_args={"no-session-persistence": None},
        env={
            "ANTHROPIC_BASE_URL": spec["endpoint"],
            "ANTHROPIC_AUTH_TOKEN": spec["nonce"],
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "DISABLE_AUTOUPDATER": "1",
            "ENABLE_TOOL_SEARCH": "false",
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "CLAUDE_CODE_DISABLE_1M_CONTEXT": "1",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "1536",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            "CLAUDE_CONFIG_DIR": os.environ["HOME"] + "/.claude",
        },
    )

    async def prompt():
        yield {"type": "user", "message": {"role": "user", "content": spec["prompt"]}}

    async with sdk.ClaudeSDKClient(options=options) as client:
        await client.query(prompt())
        async for message in client.receive_response():
            if isinstance(message, sdk.ResultMessage):
                print(
                    json.dumps(
                        {
                            "subtype": message.subtype,
                            "is_error": message.is_error,
                            "turns": message.num_turns,
                            "usage": message.usage,
                            "sdk_estimate": message.total_cost_usd,
                            "stop_reason": message.stop_reason,
                        }
                    ),
                    flush=True,
                )
                return
    raise RuntimeError("Claude Code stopped without a terminal result")


if __name__ == "__main__":
    asyncio.run(run(json.load(sys.stdin)))
