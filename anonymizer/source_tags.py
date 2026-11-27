from __future__ import annotations

import re

SOURCE_TAG_RE: re.Pattern[str] = re.compile(
    r"\s*\[\[Source::([^\]]*)\]\]\s*$", re.IGNORECASE
)
