"""
Guard the separation between calculations/figures and the app's user interface.

The calculation and figure modules must not use Streamlit, so they stay
testable and reusable outside the app (e.g. in a notebook). This test fails
if someone adds a Streamlit import there again.
"""

import ast
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).parent.parent / "src"


def imported_modules(path):
    """
    List the top-level names of all modules a Python file imports.

    Args:
        path (Path): The Python file.

    Returns:
        set[str]: E.g. {"pandas", "numpy"} for "import pandas as pd" and
        "from numpy import array".
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("file_name", ["customtools.py", "visual.py"])
def test_module_does_not_import_streamlit(file_name):
    """Calculations (customtools.py) and figures (visual.py) work without Streamlit."""
    assert "streamlit" not in imported_modules(SRC_DIR / file_name)
