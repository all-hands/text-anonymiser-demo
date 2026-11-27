from __future__ import annotations

import hashlib

import pytest

from anonymizer.demo_cache import code_shape

SOURCE = '''"""Module docstring."""
import re
from . import detectors  # a comment


@register
class Finder:
    """Class docstring."""

    pattern = re.compile(r"[A-Z]{2}\\d{4}")
    label = "COURSE"
    limit = 3

    def find(self, text: str) -> list[str]:
        """Method docstring."""
        # a comment
        return self.pattern.findall(text)[: self.limit]
'''

PINNED = "cbb0db2a26a57eda183cc6d84fca233f0b73c2e868dd7ab84d5cfcdd7196830a"


def _hash(source: str) -> str:
    return hashlib.sha256(code_shape(source).encode("utf-8")).hexdigest()


def test_shape_is_pinned() -> None:
    assert _hash(SOURCE) == PINNED


@pytest.mark.parametrize(("old", "new"), [
    ('r"[A-Z]{2}\\d{4}"', 'r"[A-Z]{3}\\d{4}"'),
    ('"COURSE"', '"CODE"'),
    ("limit = 3", "limit = 4"),
    ("@register", "@other"),
])
def test_code_changes_change_the_shape(old: str, new: str) -> None:
    assert old in SOURCE
    assert _hash(SOURCE.replace(old, new)) != PINNED


@pytest.mark.parametrize(("old", "new"), [
    ("# a comment", "# another comment"),
    ('"""Module docstring."""', '"""Another."""'),
    ('    """Class docstring."""\n', ""),
    ('        """Method docstring."""\n', '        """Other\n\n        text."""\n'),
])
def test_comments_and_docstrings_leave_the_shape(old: str, new: str) -> None:
    assert old in SOURCE
    assert _hash(SOURCE.replace(old, new)) == PINNED


def test_a_docstring_only_body_reads_as_ellipsis() -> None:
    assert code_shape('def f():\n    """Doc."""\n') == code_shape("def f():\n    ...\n")
