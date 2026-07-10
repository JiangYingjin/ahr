import subprocess
import tempfile
from langchain_core.tools import tool


@tool
def run_python(code: str) -> str:
    """Execute Python code in an isolated subprocess with a 30-second timeout."""
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            f.flush()
            result = subprocess.run(
                ["python3", f.name],
                capture_output=True,
                text=True,
                timeout=30,
            )
        output = ""
        if result.stdout:
            output += f"stdout:\n{result.stdout[:2000]}"
        if result.stderr:
            output += f"\nstderr:\n{result.stderr[:1000]}"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: execution timed out after 30s"
    except Exception as e:
        return f"Error: {e}"
