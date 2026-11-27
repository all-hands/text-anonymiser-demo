from __future__ import annotations

import warnings

from anonymizer.detectors import CustomPatternDetector


def test_from_yaml_loads_without_resource_warning(tmp_path) -> None:
    p = tmp_path / "patterns.yaml"
    p.write_text(
        "patterns:\n  - pattern: 'ABC-\\d+'\n    label: ID\n"
        "keywords:\n  - text: Hogeschool\n    label: ORG\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        det = CustomPatternDetector.from_yaml(str(p))
    labels = {s.label for s in det.detect("ABC-123 at Hogeschool")}
    assert labels == {"ID", "ORG"}


def test_from_yaml_empty_file(tmp_path) -> None:
    p = tmp_path / "empty.yaml"
    p.write_text("", encoding="utf-8")
    assert CustomPatternDetector.from_yaml(str(p)).detect("anything") == []
