"""Run the getting started page's hosted Python setup with a new user's environment."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


def test_getting_started_openrouter_setup(tmp_path, monkeypatch) -> None:
    pytest.importorskip("openai")
    from thinkless.llm import OpenRouterLLM

    page = Path(__file__).resolve().parents[2] / "docs" / "getting-started.md"
    text = page.read_text(encoding="utf-8")
    (snippet,) = [
        s for s in re.findall(r"```python\n(.*?)```", text, re.S) if "import OpenRouterLLM" in s
    ]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=offline-test-key\n", encoding="utf-8")
    namespace: dict = {}
    exec(snippet, namespace)
    llm = namespace["llm"]
    assert isinstance(llm, OpenRouterLLM)
    llm.close()
