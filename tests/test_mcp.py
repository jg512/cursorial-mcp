import json
import sys




def test_mcp_end_to_end():
    import asyncio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "cursorial.server"])) as (i, o):
            async with ClientSession(i, o) as c:
                await c.initialize()
                tools = {t.name for t in (await c.list_tools()).tools}
                a = await c.call_tool("generate_motion", dict(start=[0, 0], target=[400, 300], seed=1))
                b = await c.call_tool("play_demo", dict(url="https://example.com", steps=[]))
                return tools, a, b
    tools, a, b = asyncio.run(go())
    assert tools == {"list_elements", "generate_motion", "render_cursor", "play_demo"}
    d = json.loads(a.content[0].text)
    assert d["press_ms"] < d["release_ms"] and len(d["points"]) > 5
    assert b.isError and "localhost" in b.content[0].text
