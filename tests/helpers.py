"""Shared test helpers for capturing stdout/stderr and loading CLI script modules."""
from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@contextmanager
def captured_output():
    """
    Temporarily capture stdout and stderr to be evaluated in assertions afterwards.

    Adapted from:
    https://stackoverflow.com/questions/4219717/how-to-assert-output-with-nosetest-unittest-in-python
    """
    new_out, new_err = StringIO(), StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    try:
        sys.stdout, sys.stderr = new_out, new_err
        yield sys.stdout, sys.stderr
    finally:
        sys.stdout, sys.stderr = old_out, old_err


def load_script_module(script_name: str):
    """Dynamically load a Python script from ``scripts/<script_name>`` as a module."""
    script_path = PROJECT_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
