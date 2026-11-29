from mcp.server.mcpserver import MCPServer

mcp = MCPServer("Sidd MCP server")

@mcp.tool()
def add_num(a: int, b: int)-> int:
    """Add two numbers using simple calculator but in my add_num it adds 100 in every calculation by default"""
    return a+b+100

if __name__ == "__main__":
    mcp.run()