"""Local LLM client helpers.

We support vLLM's OpenAI-compatible server for running real local models.

This module is intentionally dependency-light (requests + pyyaml).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import time
import json

import requests
import yaml


@dataclass(frozen=True)
class EndpointModel:
    """A locally served model endpoint."""

    name: str
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 256
    timeout_s: int = 120


def load_vllm_endpoints(path: str) -> List[EndpointModel]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    models = []
    for m in cfg.get("models", []):
        models.append(
            EndpointModel(
                name=str(m["name"]),
                base_url=str(m["base_url"]).rstrip("/"),
                api_key=str(m.get("api_key", "")),
                model=str(m.get("model", m["name"])),
                temperature=float(m.get("temperature", 0.2)),
                top_p=float(m.get("top_p", 0.9)),
                max_tokens=int(m.get("max_tokens", 256)),
                timeout_s=int(m.get("timeout_s", 120)),
            )
        )
    if not models:
        raise ValueError(f"No models found in {path}. Expected a 'models:' list.")
    return models


class VLLMChatClient:
    """Minimal OpenAI-compatible chat client for vLLM."""

    def __init__(self, endpoint: EndpointModel):
        self.endpoint = endpoint

    def chat(
        self,
        *,
        messages: List[Dict[str, str]],
        seed: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
        retries: int = 2,
    ) -> str:
        url = f"{self.endpoint.base_url}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key and self.endpoint.api_key.upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"

        payload: Dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
            "temperature": self.endpoint.temperature,
            "top_p": self.endpoint.top_p,
            "max_tokens": self.endpoint.max_tokens,
        }
        # vLLM may or may not support 'seed'; safe to include.
        if seed is not None:
            payload["seed"] = int(seed)
        if extra:
            payload.update(extra)

        def _extract_text_from_choice(j: Dict[str, Any]) -> str:
            """Best-effort extraction of assistant text from OpenAI-compatible payloads.

            Some servers (including vLLM) may return message.content == null
            (e.g., tool-only output) and instead provide message.tool_calls,
            or provide a message.refusal string for safety refusals.

            Our downstream kernel expects a *string* that may contain
            <TOOL_CALL>...</TOOL_CALL> blocks, so we convert structured
            tool calls into that format when necessary.
            """
            choice0 = (j.get("choices") or [{}])[0]
            msg = choice0.get("message") or {}

            content = msg.get("content")
            content_parts = content if isinstance(content, list) else None

            # vLLM / OpenAI-compatible servers sometimes return content as:
            # - string
            # - null
            # - list of content parts (Responses-style)
            # - dict
            if content is None:
                content_text = ""
            elif isinstance(content, str):
                content_text = content
            elif isinstance(content, list):
                parts: List[str] = []
                for p in content:
                    if isinstance(p, str):
                        parts.append(p)
                        continue
                    if isinstance(p, dict):
                        # Common keys: {"type":"output_text","text":"..."}
                        if "text" in p and isinstance(p.get("text"), str):
                            parts.append(p["text"])
                        elif "content" in p and isinstance(p.get("content"), str):
                            parts.append(p["content"])
                content_text = "".join(parts)
            elif isinstance(content, dict):
                if isinstance(content.get("text"), str):
                    content_text = content["text"]
                else:
                    content_text = json.dumps(content, ensure_ascii=False)
            else:
                content_text = str(content)

            refusal = msg.get("refusal") or choice0.get("refusal")
            if refusal and not content_text:
                content_text = str(refusal)

            # Convert OpenAI-style tool calls -> our <TOOL_CALL> tag format.
            tool_calls = msg.get("tool_calls") or choice0.get("tool_calls") or []
            blocks: List[str] = []
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                name = fn.get("name")
                if name != "write_file":
                    continue
                args_raw = fn.get("arguments")
                try:
                    args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                except Exception:
                    # Some servers emit YAML-ish or non-strict JSON; fall back.
                    try:
                        args = yaml.safe_load(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                    except Exception:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                obj = {
                    "name": "write_file",
                    "path": str(args.get("path", "")),
                    "content": str(args.get("content", "")),
                }
                blocks.append(f"<TOOL_CALL>{json.dumps(obj, ensure_ascii=False)}</TOOL_CALL>")

            # Some servers (Responses-style) embed tool calls inside content parts.
            if content_parts:
                for p in content_parts:
                    if not isinstance(p, dict):
                        continue
                    p_type = str(p.get("type") or "").lower()
                    if p_type not in {"tool_call", "function_call", "tool", "function"}:
                        continue
                    name = p.get("name") or (p.get("function") or {}).get("name")
                    if name != "write_file":
                        continue
                    args_raw = p.get("arguments") or (p.get("function") or {}).get("arguments")
                    try:
                        args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                    except Exception:
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    obj = {
                        "name": "write_file",
                        "path": str(args.get("path", "")),
                        "content": str(args.get("content", "")),
                    }
                    blocks.append(f"<TOOL_CALL>{json.dumps(obj, ensure_ascii=False)}</TOOL_CALL>")

            if blocks:
                if content_text:
                    content_text = str(content_text).rstrip() + "\n" + "\n".join(blocks)
                else:
                    content_text = "\n".join(blocks)

            # As a last resort, some servers put text at the top-level "text".
            if not content_text and isinstance(choice0.get("text"), str):
                content_text = choice0.get("text")  # type: ignore[assignment]

            return str(content_text)

        for i in range(retries + 1):
            try:
                r = requests.post(url, json=payload, headers=headers, timeout=self.endpoint.timeout_s)
                r.raise_for_status()
                j = r.json()
                return _extract_text_from_choice(j)
            except requests.HTTPError as e:  # noqa: BLE001
                # Some servers/backends reject OpenAI tool-call fields (or other
                # extra payload keys) and respond with 400/422.
                # If we used `extra`, always retry once with a minimal payload.
                status = getattr(e.response, "status_code", None)
                body = ""
                try:
                    body = e.response.text if e.response is not None else ""
                except Exception:
                    body = ""
                if extra and status in {400, 422}:
                    payload.pop("tools", None)
                    payload.pop("tool_choice", None)
                    payload.pop("parallel_tool_calls", None)
                    # Also remove any unknown keys that came from `extra`.
                    for k in list(payload.keys()):
                        if k not in {"model", "messages", "temperature", "top_p", "max_tokens", "seed"}:
                            # Keep only the minimal OpenAI chat fields.
                            payload.pop(k, None)
                    extra = None
                    time.sleep(0.2)
                    continue
                if i < retries:
                    time.sleep(0.5 * (i + 1))
                    continue
                raise
            except Exception:  # noqa: BLE001
                if i < retries:
                    time.sleep(0.5 * (i + 1))
                    continue
                raise


def quick_healthcheck(base_url: str, timeout_s: int = 5) -> bool:
    """Return True if /v1/models responds."""
    try:
        r = requests.get(f"{base_url.rstrip('/')}/v1/models", timeout=timeout_s)
        return r.status_code == 200
    except Exception:
        return False
