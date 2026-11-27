from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor


class BaseLLMBackend(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str: ...

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, object],
    ) -> str:
        return self.complete(system_prompt, user_prompt)

    def free_memory(self) -> None: ...

    def complete_batch(
        self,
        system_prompt: str,
        user_prompts: Sequence[str],
        max_workers: int = 1,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[str]:
        prompts = list(user_prompts)
        total = len(prompts)
        completed = 0
        
        if max_workers <= 1 or total <= 1:
            results = []
            for p in prompts:
                results.append(self.complete(system_prompt, p))
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)
            return results

        def _run() -> list[str]:
            return asyncio.run(
                self.acomplete_batch(
                    system_prompt, prompts, max_workers, progress_callback
                )
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return _run()
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(_run).result()

    async def acomplete(self, system_prompt: str, user_prompt: str) -> str:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.complete, system_prompt, user_prompt
        )

    async def acomplete_batch(
        self,
        system_prompt: str,
        user_prompts: Sequence[str],
        max_workers: int = 8,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[str]:
        sem = asyncio.Semaphore(max_workers)
        total = len(user_prompts)
        completed = 0

        async def _bounded(prompt: str) -> str:
            nonlocal completed
            async with sem:
                res = await self.acomplete(system_prompt, prompt)
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)
                return res

        return list(await asyncio.gather(*(_bounded(p) for p in user_prompts)))
