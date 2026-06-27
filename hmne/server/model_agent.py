"""
Model agent: runs the GRPO-trained Qwen3-8B model for action selection.

In a HF ZeroGPU Space the @spaces.GPU decorator allocates a real GPU for the
duration of the call.  Outside a Space (local dev / CPU server) the decorator
is a transparent no-op so the model runs on whatever device is available.

If HMNE_ENDPOINT_URL is set the agent bypasses local loading and calls a
remote TGI endpoint instead — useful as a fallback or for local dev without
a GPU.
"""
from __future__ import annotations

import os
import re

MODEL_ID = "Rehangmu1710/hmne-qwen3-8b-grpo"

_SYSTEM = (
    "You are Agent 0 in a multi-agent strategic environment. "
    "Read the game state carefully and output exactly one <action> block."
)

# ── ZeroGPU shim ──────────────────────────────────────────────────────────────
# 'spaces' is only installed in HF Spaces; outside we define a no-op decorator.
try:
    import spaces as _spaces
    _gpu = _spaces.GPU(duration=120)
except Exception:
    def _gpu(fn):  # type: ignore[misc]
        return fn

# ── Lazy model state ──────────────────────────────────────────────────────────
_model = None
_tokenizer = None


@_gpu
def _local_infer(rendered_prompt: str) -> str:
    """Load model once (cached across calls) then generate."""
    global _model, _tokenizer

    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_tok = os.environ.get("HF_TOKEN") or None
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_tok)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_tok,
        )
        _model.eval()

    import torch

    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user",   "content": rendered_prompt},
    ]
    try:
        text = _tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,   # Qwen3: skip <think> blocks
        )
    except TypeError:
        text = _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)
    with torch.no_grad():
        out = _model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.1,
            do_sample=True,
            pad_token_id=_tokenizer.eos_token_id,
        )

    generated = _tokenizer.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    return re.sub(r"<think>.*?</think>", "", generated, flags=re.DOTALL).strip()


# ── Hardcoded Qwen3 chat template for remote TGI fallback ─────────────────────
_QWEN3_TMPL = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def _remote_infer(rendered_prompt: str, endpoint_url: str, token: str) -> str:
    from huggingface_hub import InferenceClient

    client = InferenceClient(base_url=endpoint_url, api_key=token or None)
    prompt = _QWEN3_TMPL.format(system=_SYSTEM, user=rendered_prompt)
    generated = client.text_generation(
        prompt, max_new_tokens=256, temperature=0.1, do_sample=True
    )
    return re.sub(r"<think>.*?</think>", "", generated, flags=re.DOTALL).strip()


# ── Public API ────────────────────────────────────────────────────────────────

def choose(rendered_prompt: str, *, token: str = "", endpoint_url: str = "") -> str:
    """
    Generate an action for the current game state.

    Priority:
      1. endpoint_url argument (user-provided via UI settings)
      2. HMNE_ENDPOINT_URL env var (Space Secret)
      3. Local ZeroGPU inference (default, free)
    """
    url = endpoint_url.strip() or os.environ.get("HMNE_ENDPOINT_URL", "").strip()
    tok = token.strip()        or os.environ.get("HF_TOKEN",          "").strip()

    if url:
        return _remote_infer(rendered_prompt, url, tok)

    return _local_infer(rendered_prompt)
