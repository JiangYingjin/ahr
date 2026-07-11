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
        "mcp>=1.26.0",
        "httpx>=0.27.0",
        "rich>=13.0.0",
        "tqdm>=4.66.0",
        "textual>=8.0.0",
    ],
)
