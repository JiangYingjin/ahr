from setuptools import setup, find_packages

setup(
    name="agent-harness-runtime",
    version="0.1.0",
    packages=find_packages(),
    entry_points={
        "console_scripts": [
            "agent-harness=harness_tui.cli:main",
        ],
    },
    install_requires=[
        "langchain>=1.3.0",
        "langchain-core>=1.4.0",
        "langgraph>=1.2.0",
        "langgraph-checkpoint>=4.1.0",
        "langgraph-checkpoint-sqlite>=3.1.0",
        "langchain-mcp-adapters>=0.1.0",
        "mcp>=1.26.0",
        "httpx>=0.27.0",
        "pydantic>=2.0.0",
        "rich>=13.0.0",
        "tqdm>=4.66.0",
        "textual>=8.0.0",
        "langchain-openai>=1.0.0",
    ],
)
