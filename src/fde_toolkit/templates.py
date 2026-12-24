"""Customer discovery to deployment templates (Markdown).

The templates live next to this module in ``templates/`` so they ship
with the package and can be copied into a customer project folder.
Placeholders use ``{{name}}`` so they do not clash with prompt template
variables or Markdown content.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")


def list_templates() -> list[dict]:
    """List available templates with their title and placeholders."""
    rows = []
    for path in sorted(TEMPLATE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = path.stem
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        rows.append(
            {
                "name": path.stem,
                "file": path.name,
                "title": title,
                "placeholders": placeholders(text),
            }
        )
    return rows


def placeholders(text: str) -> list[str]:
    return sorted(set(_PLACEHOLDER_RE.findall(text)))


def _template_path(name: str) -> Path:
    stem = name[:-3] if name.endswith(".md") else name
    # Reject path traversal: template names are bare file stems.
    if "/" in stem or "\\" in stem or stem.startswith("."):
        raise ValueError(f"invalid template name {name!r}")
    path = TEMPLATE_DIR / f"{stem}.md"
    if not path.is_file():
        available = ", ".join(row["name"] for row in list_templates())
        raise KeyError(f"no template {name!r}; available: {available}")
    return path


def load_template(name: str) -> str:
    return _template_path(name).read_text(encoding="utf-8")


def render_template(name: str, values: Mapping[str, object] | None = None) -> str:
    """Fill ``{{placeholder}}`` values; unfilled ones stay visible.

    Leaving unfilled placeholders in place is deliberate: a half-filled
    deployment doc should look half-filled, not silently blank.
    """
    text = load_template(name)
    supplied = dict(values or {})

    def replace(match: re.Match) -> str:
        key = match.group(1)
        return str(supplied[key]) if key in supplied else match.group(0)

    return _PLACEHOLDER_RE.sub(replace, text)


def write_template(
    name: str, destination: str | Path, values: Mapping[str, object] | None = None
) -> Path:
    """Write a rendered template to a project folder."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_template(name, values), encoding="utf-8")
    return target
