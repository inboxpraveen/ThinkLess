"""Run the README's hosted Python setup with a new user's environment."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


def test_readme_openrouter_setup(tmp_path, monkeypatch) -> None:
    pytest.importorskip("openai")
    from thinkless.llm import OpenRouterLLM

    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    (snippet,) = [
        s for s in re.findall(r"```python\n(.*?)```", readme, re.S) if "import OpenRouterLLM" in s
    ]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=offline-test-key\n", encoding="utf-8")
    namespace: dict = {}
    exec(snippet, namespace)
    llm = namespace["llm"]
    assert isinstance(llm, OpenRouterLLM)
    llm.close()
