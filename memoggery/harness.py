"""Two-operator harness protocol and stateless control harness.

Every harness declares the set of models it has access to (``model_mask``) and implements:
  - ``reset_session(session_id)``: clears active working context (operator ``R_s``) while
    retaining persistent harness state.
  - ``send_turn(prompt)``: executes one turn in the current session (operator ``T_t``)
    against ``workspace_dir`` with all model calls routed through ``proxy_base_url``.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Mapping, Optional, Protocol, runtime_checkable


@runtime_checkable
class Harness(Protocol):
    """Black-box harness interface implementing ``(T_t, R_s)`` over ``model_mask``."""

    @property
    def harness_id(self) -> str: ...

    @property
    def model_mask(self) -> frozenset[str]: ...

    def start_episode(self, *, workspace_dir: Path, proxy_base_url: str, window_ceiling_tokens: int) -> None: ...

    def reset_session(self, session_id: str) -> None: ...

    def send_turn(self, prompt: str) -> str: ...

    def finish_episode(self) -> None: ...


class StatelessControlHarness:
    """Zero-memory control harness: clears conversation history on ``reset_session()`` with no persistent store."""

    def __init__(
        self,
        *,
        model_id: str,
        api_key: str = "memog-local",
        system_prompt: str = "You are a concise, accurate engineering agent.",
        harness_id: str = "stateless",
        chat_path: str = "/v1/chat/completions",
    ) -> None:
        self._harness_id = harness_id
        self._model_id = model_id
        self._api_key = api_key
        self._system_prompt = system_prompt
        self._chat_path = chat_path
        self._proxy_base_url = ""
        self._workspace_dir: Optional[Path] = None
        self._messages: list[dict[str, str]] = []

    @property
    def harness_id(self) -> str:
        return self._harness_id

    @property
    def model_mask(self) -> frozenset[str]:
        return frozenset({self._model_id})

    def start_episode(self, *, workspace_dir: Path, proxy_base_url: str, window_ceiling_tokens: int) -> None:
        self._workspace_dir = workspace_dir
        self._proxy_base_url = proxy_base_url.rstrip("/")
        self._messages = [{"role": "system", "content": self._system_prompt}]

    def reset_session(self, session_id: str) -> None:
        self._messages = [{"role": "system", "content": self._system_prompt}]

    def send_turn(self, prompt: str) -> str:
        self._messages.append({"role": "user", "content": prompt})
        payload = {"model": self._model_id, "messages": list(self._messages)}
        req = urllib.request.Request(
            f"{self._proxy_base_url}{self._chat_path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = ""
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
        self._messages.append({"role": "assistant", "content": text})
        return text

    def finish_episode(self) -> None:
        self._messages = []
