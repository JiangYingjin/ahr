import os
from langchain_core.tools import tool


@tool
def read_file(path: str) -> str:
    """Read the contents of a file from the allowed workspace directory."""
    workspace = os.path.abspath("/tmp/agent-workspace")
    abs_path = os.path.abspath(os.path.join(workspace, path))
    if not abs_path.startswith(workspace):
        return "Error: path traversal detected"
    if not os.path.exists(abs_path):
        return f"Error: file not found: {path}"
    with open(abs_path) as f:
        return f.read()


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file in the allowed workspace directory."""
    workspace = os.path.abspath("/tmp/agent-workspace")
    abs_path = os.path.abspath(os.path.join(workspace, path))
    if not abs_path.startswith(workspace):
        return "Error: path traversal detected"
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w") as f:
        f.write(content)
    return f"Written {len(content)} bytes to {path}"


@tool
def list_directory(path: str = "/") -> list[str]:
    """List files and directories in a given path."""
    workspace = os.path.abspath("/tmp/agent-workspace")
    abs_path = os.path.abspath(os.path.join(workspace, path))
    if not abs_path.startswith(workspace):
        return ["Error: path traversal detected"]
    if not os.path.exists(abs_path):
        return [f"Error: directory not found: {path}"]
    return os.listdir(abs_path)
