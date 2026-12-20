"""LLM harness: local-first Ollama backend, typed JSON generation with repair.

Design rules:
- The model only fills typed slots. Control flow, retries, budget = Python.
- Bad JSON never kills a stage: validate -> repair prompt with the exact
  validation errors -> structured fallback error. Never a crash mid-run.
- Every call lands in the CostLedger with a prompt hash.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from .core import sha256_text
from .evaltypes import CostEntry, CostLedger

T = TypeVar("T", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


class PromptLibrary:
    """Numbered prompts are committed artifacts, referenced by hash everywhere."""

    def __init__(self, directory: Path | None = None):
        self.directory = directory or PROMPTS_DIR

    def load(self, name: str) -> str:
        path = self.directory / f"{name}.md"
        if not path.exists():
            raise FileNotFoundError(f"prompt artifact missing: {path}")
        return path.read_text(encoding="utf-8")

    def render(self, name: str, **vars: str) -> tuple[str, str]:
        """Returns (rendered_prompt, sha256_of_template)."""
        template = self.load(name)
        rendered = template
        for key, val in vars.items():
            rendered = rendered.replace("{{" + key + "}}", str(val))
        leftover = re.findall(r"\{\{(\w+)\}\}", rendered)
        if leftover:
            raise ValueError(f"unfilled prompt variables {leftover} in {name}")
        return rendered, sha256_text(template)


def _default_ollama_host() -> str:
    env_host = os.environ.get("OLLAMA_HOST", "").strip()
    if not env_host:
        return "http://127.0.0.1:11434"
    if not env_host.startswith(("http://", "https://")):
        env_host = "http://" + env_host
    return env_host.rstrip("/")


class OllamaBackend:
    """Thin, inspectable HTTP client. No SDK magic between us and the model."""

    def __init__(self, host: str | None = None, model: str | None = None,
                 embed_model: str = "nomic-embed-text", timeout: int = 240):
        self.host = (host or _default_ollama_host()).rstrip("/")
        self.model = model or os.environ.get("FORGE_MODEL", "qwen2.5:7b-instruct")
        self.embed_model = embed_model
        self.timeout = timeout
        self._available_cache: bool | None = None
        self._embed_cache: dict[str, list[float]] = {}

    def available(self) -> bool:
        """Server up AND both models pulled. Only success is cached."""
        if not self._available_cache:
            self._available_cache = self.problem() is None
        return self._available_cache

    def problem(self) -> str | None:
        """None when ready, else the exact command that fixes it."""
        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=3).json()
        except (requests.RequestException, ValueError):
            return f"Ollama is not reachable at {self.host} - start it with: ollama serve"
        have = {m["name"] for m in tags.get("models", [])}
        for m in (self.model, self.embed_model):
            if m not in have and f"{m}:latest" not in have:
                return f"model '{m}' is not installed - run: ollama pull {m}"
        return None

    def _post_with_retry(self, path: str, payload: dict, retries: int = 2) -> dict:
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                r = requests.post(f"{self.host}{path}", json=payload, timeout=self.timeout)
                r.raise_for_status()
                return r.json()
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
            except requests.HTTPError as exc:
                last_exc = exc
                status = exc.response.status_code if exc.response is not None else 0
                if status >= 500 and attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def generate(self, prompt: str, system: str | None = None, temperature: float = 0.2,
                 max_tokens: int = 2048, schema: dict | None = None) -> tuple[str, dict]:
        payload: dict = {
            "model": self.model, "prompt": prompt, "stream": False, "keep_alive": "2h",
            "options": {"temperature": temperature, "num_predict": max_tokens, "seed": 42,
                        "num_ctx": 8192},
        }
        if system:
            payload["system"] = system
        if schema:
            payload["format"] = schema  # constrained decoding: invalid JSON cannot be sampled
        data = self._post_with_retry("/api/generate", payload)
        return data.get("response", ""), {
            "prompt_eval_count": data.get("prompt_eval_count", 0),
            "eval_count": data.get("eval_count", 0),
        }

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            key = text[:8000]
            if key in self._embed_cache:
                vectors.append(self._embed_cache[key])
                continue
            data = self._post_with_retry("/api/embeddings", {
                "model": self.embed_model, "prompt": key, "keep_alive": "2h"})
            vec = data["embedding"]
            self._embed_cache[key] = vec
            vectors.append(vec)
        return vectors


class StructuredGenError(RuntimeError):
    def __init__(self, message: str, raw: str, errors: list[str]):
        super().__init__(message)
        self.raw = raw
        self.errors = errors


def _extract_json(text: str) -> str:
    """Pull the outermost JSON object out of a model response."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def _strict_schema(model: Type[BaseModel]) -> dict:
    """Every field required, or constrained decoding may skip the ones with defaults."""
    schema = model.model_json_schema()
    for obj in (schema, *schema.get("$defs", {}).values()):
        if "properties" in obj:
            obj["required"] = list(obj["properties"])
    return schema


class Harness:
    """Typed generation with the repair loop. This is the only door to the model."""

    def __init__(self, backend: OllamaBackend | None = None, ledger: CostLedger | None = None,
                 prompts: PromptLibrary | None = None):
        self.backend = backend or OllamaBackend()
        self.ledger = ledger or CostLedger()
        self.prompts = prompts or PromptLibrary()

    def _record(self, stage: str, prompt_sha: str, usage: dict, latency_ms: int) -> None:
        self.ledger.add(CostEntry(
            stage=stage, model=self.backend.model, prompt_sha=prompt_sha[:16],
            in_tokens=usage.get("prompt_eval_count", 0), out_tokens=usage.get("eval_count", 0),
            latency_ms=latency_ms,
        ))

    def ask_json(self, schema: Type[T], prompt: str, *, stage: str = "unknown",
                 system: str | None = None, prompt_sha: str = "ad-hoc",
                 max_repairs: int = 3, temperature: float = 0.2) -> T:
        """Generate -> validate -> repair-with-exact-errors -> fail loud, never crash."""
        sys_line = system or (
            "You are a precise extraction engine. You output ONLY valid JSON matching "
            "the requested schema. No prose, no markdown fences, no commentary."
        )
        repair_prompt = prompt
        last_raw, last_errors = "", ["no response"]
        for _attempt in range(max_repairs + 1):
            t0 = time.time()
            raw, usage = self.backend.generate(
                repair_prompt, system=sys_line, temperature=temperature, schema=_strict_schema(schema))
            self._record(stage, prompt_sha, usage, int((time.time() - t0) * 1000))
            last_raw = raw
            candidate = _extract_json(raw)
            try:
                return schema.model_validate_json(candidate)
            except ValidationError as exc:
                last_errors = [f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors()]
                schema_json = json.dumps(schema.model_json_schema(), indent=1)
                repair_prompt = (
                    f"Your previous JSON output was INVALID against this schema:\n{schema_json}\n\n"
                    f"PREVIOUS OUTPUT:\n{candidate[:3000]}\n\n"
                    f"VALIDATION ERRORS:\n- " + "\n- ".join(last_errors) + "\n\n"
                    "Return the CORRECTED complete JSON object only. Fix every listed error."
                )
        raise StructuredGenError(
            f"structured generation failed after {max_repairs} repairs at stage '{stage}'",
            last_raw, last_errors,
        )

    def ask_text(self, prompt: str, *, stage: str = "unknown", system: str | None = None,
                 prompt_sha: str = "ad-hoc", temperature: float = 0.4) -> str:
        t0 = time.time()
        raw, usage = self.backend.generate(prompt, system=system, temperature=temperature)
        self._record(stage, prompt_sha, usage, int((time.time() - t0) * 1000))
        return raw

    def yes_no(self, question: str, *, stage: str = "judge", prompt_sha: str = "ad-hoc") -> bool:
        """A single binary judgment — the atom the whole judge is built from."""
        out = self.ask_text(
            f"{question}\n\nAnswer with exactly one word: YES or NO.",
            stage=stage, prompt_sha=prompt_sha, temperature=0.0,
            system="You are a strict binary classifier. One word only: YES or NO.",
        )
        return out.strip().upper().startswith("Y")

