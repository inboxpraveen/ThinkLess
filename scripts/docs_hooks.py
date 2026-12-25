"""MkDocs hooks: show the cross-references of docstrings as names.

Docstrings refer to code as Sphinx does, with a role and a path. The API page
would print the role, so ``~thinkless.Engine`` with its role becomes a plain
``Engine``.
"""

from __future__ import annotations

import re
from typing import Any

ROLE = re.compile(r":(?:class|meth|func|mod|attr|exc|data):<code>(~?)([\w.]+)</code>")


def _name(match: re.Match[str]) -> str:
    path = match.group(2)
    return f"<code>{path.rpartition('.')[2] if match.group(1) else path}</code>"


def on_page_content(html: str, **_: Any) -> str:
    return ROLE.sub(_name, html)
