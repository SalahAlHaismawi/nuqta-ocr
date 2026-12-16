"""Generation backends.

Local (need the [torch] or [vllm] extra): Hugging Face transformers and vLLM.
Server (no torch needed, only this package): any OpenAI-compatible endpoint (llama-server, vLLM serve, LM Studio, ...)
and Ollama's native API.

Every backend asks for the settings the published numbers were measured with: greedy decoding (temperature 0), no
repetition penalty, thinking off. Servers can still override some of these (an Ollama Modelfile's repeat_penalty, a
chat template that thinks); what the backend can see of that is collected in `backend.warnings`.
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
import warnings as _warnings
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

MAX_NEW_TOKENS = 8192
SETTINGS = {"temperature": 0.0, "repetition_penalty": 1.0, "enable_thinking": False}


class _Warn:
    """Collects settings warnings once each (and shows them once through `warnings`)."""

    def __init__(self):
        self.warnings: list[str] = []

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)
            _warnings.warn("nuqta: " + msg, RuntimeWarning, stacklevel=3)

    def _check_text(self, text: str, reasoning: str = "") -> None:
        if "<think>" in (text or "") or (reasoning or "").strip():
            self.warn("the server is thinking before it answers (thinking must be off: start llama-server with "
                      "--reasoning-budget 0 / --jinja, or use a chat template with enable_thinking=false); the "
                      "<think> part is removed from the text, but readings are slower and can be worse")


def _data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class TransformersBackend(_Warn):
    def __init__(self, model: str, device_map: str = "auto", dtype: str = "bfloat16"):
        super().__init__()
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:
            raise ImportError("the transformers backend needs torch: pip install \"nuqta-ocr[torch]\" (or [fast] / "
                              "[vllm]); or read through a server with OCR(model, base_url=...)") from e

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=getattr(torch, dtype),
                                                                 device_map=device_map)
        self.model.eval()
        # stop at the end of the answer turn: the checkpoints' generation_config names only <|endoftext|>, so without
        # this generate() runs on into new chat turns up to max_new_tokens (vLLM stops via the chat template)
        tok = self.processor.tokenizer
        self.eos = [i for i in {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id,
                                tok.convert_tokens_to_ids("<|endoftext|>")} if isinstance(i, int) and i >= 0]

    def generate(self, items: list[tuple[Image.Image, str]], max_new_tokens: int = MAX_NEW_TOKENS) -> list[str]:
        out = []
        for im, prompt in items:  # one at a time: pages differ a lot in size, padding a batch wastes memory
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
            inputs = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                        return_dict=True, return_tensors="pt",
                                                        enable_thinking=False).to(self.model.device)
            with self.torch.inference_mode():
                # explicit settings: a checkpoint's generation_config may carry a repetition penalty or sampling
                ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0,
                                         no_repeat_ngram_size=0, eos_token_id=self.eos, pad_token_id=self.eos[0])
            text = self.processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            self._check_text(text)
            out.append(text)
        return out


class VLLMBackend(_Warn):
    def __init__(self, model: str, gpu_memory_utilization: float = 0.85, max_model_len: int = 16384, **kw):
        super().__init__()
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=model, gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                       limit_mm_per_prompt={"image": 1}, **kw)
        self.SamplingParams = SamplingParams

    def generate(self, items: list[tuple[Image.Image, str]], max_new_tokens: int = MAX_NEW_TOKENS) -> list[str]:
        convs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _data_url(im)}},
                                                {"type": "text", "text": prompt}]}] for im, prompt in items]
        sp = self.SamplingParams(temperature=0.0, max_tokens=max_new_tokens, repetition_penalty=1.0)
        res = self.llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        out = [r.outputs[0].text for r in res]
        for t in out:
            self._check_text(t)
        return out


RETRIES = 3  # extra attempts after a dropped connection or a 429 / 5xx answer
RETRY_WAIT = 1.0  # seconds before the first retry; doubles each time
RETRY_STATUS = (408, 429, 500, 502, 503, 504)


def is_ollama(base_url: str) -> bool:
    """True when base_url is an Ollama server (native API, no /v1): asks the server, so any port works; falls back
    to Ollama's default port 11434 when the server does not answer."""
    url = base_url.rstrip("/")
    if url.endswith("/v1") or "/v1/" in url:
        return False
    try:
        with urllib.request.urlopen(url + "/api/version", timeout=3) as r:
            return "version" in json.loads(r.read())
    except Exception:
        return ":11434" in url


class _HTTPBackend(_Warn):
    def __init__(self, model: str, base_url: str, api_key: str | None = None, timeout: float = 600,
                 concurrency: int = 4):
        super().__init__()
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key, self.timeout, self.concurrency = api_key, timeout, max(1, concurrency)

    def _post(self, path: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        data = json.dumps(body).encode()
        for attempt in range(RETRIES + 1):
            req = urllib.request.Request(self.base_url + path, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                msg = f"{self.base_url + path}: HTTP {e.code}: {e.read()[:500].decode(errors='replace')}"
                if e.code not in RETRY_STATUS or attempt == RETRIES:
                    raise RuntimeError(msg) from e
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                # a busy or restarting server: wait and send again (connection refused, reset, timed out)
                if attempt == RETRIES:
                    raise RuntimeError(f"{self.base_url + path}: {e}") from e
            time.sleep(RETRY_WAIT * 2 ** attempt)
        raise AssertionError("unreachable")

    def generate(self, items: list[tuple[Image.Image, str]], max_new_tokens: int = MAX_NEW_TOKENS) -> list[str]:
        if len(items) == 1:
            return [self._one(*items[0], max_new_tokens)]
        with ThreadPoolExecutor(self.concurrency) as pool:  # servers batch concurrent requests
            return list(pool.map(lambda it: self._one(*it, max_new_tokens), items))


class OpenAIBackend(_HTTPBackend):
    """Any OpenAI-compatible chat endpoint: llama-server (llama.cpp), vLLM serve, SGLang, LM Studio.

    base_url is the API root, e.g. http://localhost:8080/v1. For Ollama prefer OllamaBackend (base_url without /v1):
    its OpenAI endpoint ignores repeat_penalty, and Ollama's default (1.1) hurts Arabic readings."""

    def _one(self, im: Image.Image, prompt: str, max_new_tokens: int) -> str:
        body = {
            "model": self.model, "max_tokens": max_new_tokens, "temperature": 0.0, "top_p": 1.0,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _data_url(im)}},
                                                      {"type": "text", "text": prompt}]}],
            # each server reads the names it knows and ignores the rest
            "repetition_penalty": 1.0,                          # vLLM, SGLang
            "repeat_penalty": 1.0,                              # llama-server
            "frequency_penalty": 0.0, "presence_penalty": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},  # vLLM, SGLang, llama-server --jinja
        }
        choice = self._post("/chat/completions", body)["choices"][0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        self._check_text(text, msg.get("reasoning_content") or msg.get("reasoning") or "")
        if choice.get("finish_reason") == "length":
            self.warn(f"a reading hit the {max_new_tokens}-token limit (if this is not a loop, the server's context "
                      "may be too small: llama-server -c 16384 or more)")
        return text


class OllamaBackend(_HTTPBackend):
    """Ollama's native /api/chat (base_url like http://localhost:11434). Sends repeat_penalty 1.0, temperature 0 and
    think=false explicitly, so a Modelfile's settings cannot change the reading. `options` adds Ollama options
    (e.g. {"num_gpu": 0} for CPU only); the reading settings above cannot be overridden."""

    def __init__(self, model: str, base_url: str, options: dict | None = None, **kw):
        super().__init__(model, base_url, **kw)
        self.options = dict(options or {})

    def _one(self, im: Image.Image, prompt: str, max_new_tokens: int) -> str:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        body = {
            "model": self.model, "stream": False, "think": False,
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(buf.getvalue()).decode()]}],
            "options": {"num_ctx": 16384, **self.options, "temperature": 0.0, "top_k": 1, "repeat_penalty": 1.0,
                        "num_predict": max_new_tokens},
        }
        r = self._post("/api/chat", body)
        msg = r.get("message") or {}
        text = msg.get("content") or ""
        self._check_text(text, msg.get("thinking") or "")
        if r.get("done_reason") == "length":
            self.warn(f"a reading hit the {max_new_tokens}-token limit")
        return text


BACKENDS = ("auto", "transformers", "vllm", "openai", "ollama")


def make_backend(model: str, backend: str = "auto", **kw):
    if backend == "auto":
        if kw.get("base_url"):
            backend = "ollama" if is_ollama(kw["base_url"]) else "openai"
        else:
            try:
                import vllm  # noqa: F401
                backend = "vllm"
            except ImportError:
                backend = "transformers"
    if backend in ("openai", "ollama"):
        if not kw.get("base_url"):
            raise ValueError(f"the {backend} backend needs base_url=")
        return (OpenAIBackend if backend == "openai" else OllamaBackend)(model, **kw)
    if kw.get("base_url"):
        raise ValueError(f"base_url is only for the openai / ollama backends, not {backend!r}")
    if backend == "vllm":
        return VLLMBackend(model, **kw)
    if backend == "transformers":
        return TransformersBackend(model, **kw)
    raise ValueError(f"unknown backend {backend!r} ({', '.join(BACKENDS)})")
