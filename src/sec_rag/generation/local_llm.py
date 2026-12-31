"""Load and run a small local instruction model."""

from __future__ import annotations

from functools import lru_cache
from typing import Any


DEFAULT_GENERATION_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_MAX_NEW_TOKENS = 300


class LocalLLMError(RuntimeError):
    """Raised when the local language model cannot generate an answer."""


def _load_component(loader: Any, model_name: str) -> Any:
    settings = {"trust_remote_code": False}
    try:
        return loader.from_pretrained(
            model_name,
            local_files_only=True,
            **settings,
        )
    except Exception:
        pass

    try:
        return loader.from_pretrained(model_name, **settings)
    except Exception as exc:
        raise LocalLLMError(
            f"Could not load local answer model {model_name!r}. The first run needs "
            "internet access to download it; later runs use the local cache. "
            f"Details: {exc}"
        ) from exc


@lru_cache(maxsize=1)
def load_generator(
    model_name: str = DEFAULT_GENERATION_MODEL,
) -> tuple[Any, Any, str]:
    """Load the tokenizer and model, preferring Apple's GPU when available."""

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise LocalLLMError(
            "Local generation dependencies are missing. Run pip install -r requirements.txt."
        ) from exc

    tokenizer = _load_component(AutoTokenizer, model_name)
    model = _load_component(AutoModelForCausalLM, model_name)

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    try:
        model.to(device)
        model.eval()
    except Exception as exc:
        raise LocalLLMError(
            f"Could not move the local answer model to {device}: {exc}"
        ) from exc
    return tokenizer, model, device


def generate_answer(
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> str:
    """Generate one deterministic response from the local instruction model."""

    if max_new_tokens <= 0:
        raise LocalLLMError("max-new-tokens must be greater than zero.")

    try:
        import torch
    except ImportError as exc:
        raise LocalLLMError("PyTorch is not installed.") from exc

    tokenizer, model, device = load_generator()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=False).to(device)
        input_tokens = int(inputs["input_ids"].shape[1])
        context_limit = int(getattr(model.config, "max_position_embeddings", 32768))
        if input_tokens + max_new_tokens > context_limit:
            raise LocalLLMError(
                f"The retrieved context is too long ({input_tokens} tokens) for the "
                f"local answer model's {context_limit}-token limit."
            )

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = output[0, input_tokens:]
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    except LocalLLMError:
        raise
    except Exception as exc:
        raise LocalLLMError(f"Local answer generation failed: {exc}") from exc

    if not answer:
        raise LocalLLMError("The local model returned an empty answer.")
    return answer
