"""
MCP server over stdio (``mb mcp``).

Every tool runs an ``mb`` command in a process of its own, so the server never loads torch or
TensorFlow and a crash ends only one call. Importing :mod:`mb.mcp_server.server` needs the
``mcp`` extra; nothing else in the package does.
"""
