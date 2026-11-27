from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .llm.base import BaseLLMBackend


@dataclass(frozen=True)
class ParaphraseResult:
    original: str
    paraphrased: str


_SYSTEM_PROMPT = (
    "You are a professional text rewriter specialising in academic feedback "
    "anonymization. Your goal is to rewrite the comment so that the original "
    "author's writing style is completely unrecognisable, while keeping every "
    "factual point, sentiment, and suggestion intact.\n\n"
    "Rules:\n"
    "1. Preserve the exact meaning, sentiment, and all factual points.\n"
    "2. Use a completely neutral, generic academic writing style.\n"
    "3. Do NOT add, invent, or remove any information.\n"
    "4. Keep placeholder tokens like [NAME], [EMAIL], [ORG] etc. exactly as "
    "they appear — do not expand or remove them.\n"
    "5. Return ONLY the rewritten comment, nothing else.\n"
    "6. Maintain roughly the same length as the original."
)


class Paraphraser:
    def __init__(self, llm: BaseLLMBackend) -> None:
        self._llm = llm

    def paraphrase(self, comment: str) -> ParaphraseResult:
        if not comment.strip():
            return ParaphraseResult(original=comment, paraphrased=comment)

        rewritten = self._llm.complete(_SYSTEM_PROMPT, comment).strip() or comment
        return ParaphraseResult(original=comment, paraphrased=rewritten)

    def paraphrase_batch(
        self, 
        comments: list[str], 
        max_workers: int = 1,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[ParaphraseResult]:
        indices_and_comments = [
            (i, c) for i, c in enumerate(comments) if c.strip()
        ]
        blanks = {i for i in range(len(comments)) if not comments[i].strip()}

        if not indices_and_comments:
            if progress_callback:
                progress_callback(1, 1)
            return [ParaphraseResult(original=c, paraphrased=c) for c in comments]

        idxs, non_blank = zip(*indices_and_comments)
        rewrites = self._llm.complete_batch(
            _SYSTEM_PROMPT, 
            list(non_blank), 
            max_workers=max_workers,
            progress_callback=progress_callback,
        )

        results: list[ParaphraseResult | None] = [None] * len(comments)
        for i, c in enumerate(comments):
            if i in blanks:
                results[i] = ParaphraseResult(original=c, paraphrased=c)
        for idx, orig, rewrite in zip(idxs, non_blank, rewrites):
            results[idx] = ParaphraseResult(
                original=orig, paraphrased=rewrite.strip() or orig
            )

        return results  # type: ignore[return-value]
