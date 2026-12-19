"""Two-operator harness protocol and concrete harness adapters.

Every harness declares the set of models it has access to (``model_mask``) and implements:
  - ``reset_session(session_id)``: clears active working context (operator ``R_s``) while
    retaining persistent harness state.
  - ``send_turn(prompt)``: executes one turn in the current session (operator ``T_t``)
    against ``workspace_dir`` with all model calls routed through ``proxy_base_url``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Protocol, runtime_checkable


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


class HermesHarness:
    """Hermes Agent adapter using an isolated ``HERMES_HOME`` per episode.

    Supports single-model or multi-model configurations (via ``extra_models`` / ``extra_config``)
    over the exact same CLI execution path, declaring the full accessible ``model_mask``.
    """

    def __init__(
        self,
        *,
        harness_id: str,
        model_id: str,
        extra_models: Iterable[str] = (),
        hermes_bin: str = "hermes",
        provider: str = "custom",
        memory_provider: Optional[str] = None,
        context_engine: Optional[str] = None,
        plugin_dirs: tuple[Path, ...] = (),
        extra_config: Optional[Mapping[str, Any]] = None,
        api_key_env: str = "OPENAI_API_KEY",
        turn_timeout_seconds: float = 300.0,
        keep_hermes_home: bool = False,
    ) -> None:
        self._harness_id = harness_id
        self._model_id = model_id
        self._model_mask = frozenset({model_id, *extra_models})
        self.hermes_bin = hermes_bin
        self.provider = provider
        self.memory_provider = memory_provider
        self.context_engine = context_engine
        self.plugin_dirs = tuple(Path(p) for p in plugin_dirs)
        self.extra_config = dict(extra_config or {})
        self.api_key_env = api_key_env
        self.turn_timeout_seconds = float(turn_timeout_seconds)
        self.keep_hermes_home = bool(keep_hermes_home)

        self._hermes_home: Optional[Path] = None
        self._workspace_dir: Optional[Path] = None
        self._proxy_base_url: str = ""
        self._current_session_id: Optional[str] = None
        self._session_turn_count: int = 0
        self._started_cli: bool = False

    @property
    def harness_id(self) -> str:
        return self._harness_id

    @property
    def model_mask(self) -> frozenset[str]:
        return self._model_mask

    @property
    def hermes_home(self) -> Optional[Path]:
        return self._hermes_home

    def build_config_dict(self, *, proxy_base_url: str, window_ceiling_tokens: int) -> dict[str, Any]:
        """Build isolated ``config.yaml`` routing model calls through ``proxy_base_url``."""
        hermes_min_ctx = 64_000
        if window_ceiling_tokens > 0 and window_ceiling_tokens < hermes_min_ctx:
            effective_ctx = hermes_min_ctx
            threshold = max(0.05, min(0.80, round((0.80 * window_ceiling_tokens) / hermes_min_ctx, 4)))
        else:
            effective_ctx = max(hermes_min_ctx, window_ceiling_tokens)
            threshold = 0.80

        cfg: dict[str, Any] = {
            "model": {
                "default": self._model_id,
                "provider": self.provider,
                "base_url": f"{proxy_base_url.rstrip('/')}/v1",
                "context_length": effective_ctx,
            },
            "compression": {
                "enabled": True,
                "threshold": threshold,
            },
        }
        if self.memory_provider:
            cfg.setdefault("memory", {})["provider"] = self.memory_provider
        if self.context_engine:
            cfg.setdefault("context", {})["engine"] = self.context_engine
        for k, v in self.extra_config.items():
            cfg[k] = v
        return cfg

    def start_episode(self, *, workspace_dir: Path, proxy_base_url: str, window_ceiling_tokens: int) -> None:
        self._workspace_dir = workspace_dir
        self._proxy_base_url = proxy_base_url.rstrip("/")
        self._hermes_home = Path(tempfile.mkdtemp(prefix=f"memog_{self._harness_id}_"))
        plugins_root = self._hermes_home / "plugins"
        plugins_root.mkdir(parents=True, exist_ok=True)
        for src in self.plugin_dirs:
            dst = plugins_root / src.name
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "tests"),
            )
        cfg = self.build_config_dict(
            proxy_base_url=self._proxy_base_url,
            window_ceiling_tokens=window_ceiling_tokens,
        )
        (self._hermes_home / "config.yaml").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        self._current_session_id = None
        self._session_turn_count = 0
        self._started_cli = False

    def reset_session(self, session_id: str) -> None:
        self._current_session_id = session_id
        self._session_turn_count = 0

    def build_turn_command(self) -> list[str]:
        """Build ``hermes chat`` command for the active session and workspace."""
        if self._workspace_dir is None:
            raise RuntimeError("HermesHarness.start_episode() must be called first")
        cmd = [
            self.hermes_bin,
            "chat",
            "--query-file",
            "-",
            "--oneshot",
            "-Q",
            "--yolo",
            "--no-restore-cwd",
            "--in",
            str(self._workspace_dir),
        ]
        if self._current_session_id:
            cmd.extend(["--continue", self._current_session_id, "--create-if-missing"])
        return cmd

    def send_turn(self, prompt: str) -> str:
        if self._hermes_home is None or self._workspace_dir is None:
            raise RuntimeError("HermesHarness.start_episode() must be called first")
        env = dict(os.environ)
        env["HERMES_HOME"] = str(self._hermes_home)
        env["OPENAI_BASE_URL"] = f"{self._proxy_base_url}/v1"
        env["ANTHROPIC_BASE_URL"] = self._proxy_base_url
        env.setdefault(self.api_key_env, "memog-proxy-key")

        cmd = self.build_turn_command()
        self._started_cli = True
        proc = subprocess.run(
            cmd,
            input=prompt,
            cwd=str(self._workspace_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=self.turn_timeout_seconds,
        )
        self._session_turn_count += 1
        if proc.returncode != 0:
            raise RuntimeError(
                f"HermesHarness ({self._harness_id}) turn failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return proc.stdout.strip()

    def finish_episode(self) -> None:
        if self._hermes_home is not None:
            if self._started_cli:
                env = dict(os.environ)
                env["HERMES_HOME"] = str(self._hermes_home)
                try:
                    subprocess.run(
                        [self.hermes_bin, "gateway", "stop"],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=15.0,
                    )
                except Exception:
                    pass
            if not self.keep_hermes_home:
                shutil.rmtree(self._hermes_home, ignore_errors=True)
        self._hermes_home = None
        self._started_cli = False
