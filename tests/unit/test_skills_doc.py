"""The Python examples in SKILLS.md parse and import names that exist."""

import ast
import importlib
import pathlib
import re

SKILLS = pathlib.Path(__file__).parents[2] / "SKILLS.md"


def _imports() -> list[tuple[str, str]]:
    """Return ``(module, name)`` for every core_lens import in the examples."""
    blocks = re.findall(r"```python\n(.*?)```", SKILLS.read_text("utf-8"), re.S)
    return [
        (node.module, alias.name)
        for block in blocks
        for node in ast.walk(ast.parse(block))
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.split(".")[0] == "core_lens"
        for alias in node.names
    ]


def test_imported_names_exist() -> None:
    imports = _imports()
    assert imports
    missing = [
        f"{module}.{name}"
        for module, name in imports
        if not hasattr(importlib.import_module(module), name)
    ]
    assert missing == []
