"""MCP server: exposes the sports knowledge base to any MCP client (e.g. Claude Desktop).
The client starts this file itself. Never print() here: stdout carries the MCP protocol."""
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # clients may launch from another folder

from mcp.server.mcpserver import MCPServer
from rag import answer, retrieve

mcp = MCPServer("sports-knowledge-base")


@mcp.tool()
def search_sports_kb(query: str, k: int = 5) -> list[dict]:
    """Search a knowledge base of Wikipedia articles on football and tennis (Barcelona, Messi,
    Grand Slams, Djokovic and more). Returns the most relevant text chunks with their source
    article, so the caller can write its own answer and cite sources."""
    return retrieve(query, k=min(max(k, 1), 10))


@mcp.tool()
def ask_sports_kb(question: str) -> dict:
    """Answer a football or tennis question using only the knowledge base. Returns the answer
    and the source articles it used. Says it doesn't know if the answer isn't in the articles."""
    return answer(question)


if __name__ == "__main__":
    mcp.run()