from __future__ import annotations

from .base import ModelAdapter, ModelInfo


class HuggingFaceAdapter(ModelAdapter):
    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        max_new_tokens: int = 512,
        temperature: float = 0.3,
        torch_dtype: str = "auto",
    ) -> None:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        self._model_id = model_id
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "auto": "auto",
        }
        resolved_dtype = dtype_map.get(torch_dtype, "auto")

        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=resolved_dtype,
                device_map=device if device == "auto" else None,
            )
        except (ValueError, OSError):
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                torch_dtype=resolved_dtype,
                device_map=device if device == "auto" else None,
            )

        if device != "auto":
            self._model = self._model.to(device)

        self._model.eval()
        self._device = device

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=self._model_id,
            backend="huggingface",
            params={
                "max_new_tokens": self._max_new_tokens,
                "temperature": self._temperature,
            },
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        import torch

        prompt = f"{system_prompt}\n\n{user_prompt}"
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True)
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        gen_kwargs: dict = {"max_new_tokens": self._max_new_tokens}
        if self._temperature > 0:
            gen_kwargs.update(temperature=self._temperature, do_sample=True)
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    def warmup(self) -> None:
        self.generate("You are a helpful assistant.", "Hi")
