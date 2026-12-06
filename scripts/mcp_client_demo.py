
import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
SERVER_SCRIPT = os.path.join(
    PROJECT_ROOT, "mcp_server", "server.py"
)


async def run_mcp_client_verification():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not set. Set it in PowerShell before running."
        )

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
        env={
            **os.environ,
            "DATABASE_URL": database_url,
            "MCP_TRANSPORT": "stdio",
        },
    )

    async with stdio_client(server_params) as (
        read_stream,
        write_stream,
    ):
        async with ClientSession(read_stream, write_stream) as session:
            init_result = await session.initialize()
            print(
                "Connected to:",
                init_result.serverInfo.name,
                init_result.serverInfo.version,
            )

            tools_resp = await session.list_tools()
            print("\nAvailable tools:")
            for tool in tools_resp.tools:
                print(f"- {tool.name}: {tool.description}")

            resources_resp = await session.list_resources()
            print("\nAvailable resources:")
            for resource in resources_resp.resources:
                print(f"- {resource.uri}")

            prompts_resp = await session.list_prompts()
            print("\nAvailable prompts:")
            for prompt in prompts_resp.prompts:
                print(f"- {prompt.name}: {prompt.description}")

            user_res = await session.call_tool(
                "postgres_user_lookup",
                arguments={"email": "student@example.com"},
            )
            print("\nPostgreSQL user lookup:")
            for item in user_res.content:
                if hasattr(item, "text"):
                    print(item.text)

            finance_res = await session.call_tool(
                "finance_calculator",
                arguments={
                    "operation": "roi",
                    "initial_value": 25000,
                    "final_value": 38500,
                },
            )
            print("\nFinance calculator:")
            for item in finance_res.content:
                if hasattr(item, "text"):
                    print(item.text)

            rag_res = await session.call_tool(
                "search_knowledge_base",
                arguments={
                    "query": "authentication and token expiration",
                    "top_k": 2,
                },
            )
            print("\nKnowledge base search:")
            for item in rag_res.content:
                if hasattr(item, "text"):
                    print(item.text)

            summary_res = await session.read_resource(
                "enterprise://platform/summary"
            )
            print("\nPlatform summary:")
            for item in summary_res.contents:
                if hasattr(item, "text"):
                    print(item.text)


if __name__ == "__main__":
    asyncio.run(run_mcp_client_verification())
