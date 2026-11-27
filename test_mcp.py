"""Quick check that the MCP server starts and lists its tools. Run: python test_mcp.py"""
import asyncio
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    params = StdioServerParameters(command=sys.executable, args=["mcp_server.py"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])
            result = await session.call_tool("search_sports_kb", {"query": "Where was Messi born?", "k": 2})
            print(result.content[0].text[:500] if result.content else result)

asyncio.run(main())