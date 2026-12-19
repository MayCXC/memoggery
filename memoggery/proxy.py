"""Local HTTP wire-metering, model-mask enforcement, and active context ceiling proxy.

Routes OpenAI, Anthropic, and Gemini inference traffic (JSON and SSE streaming), enforces:
  1. Model access mask ``allowed_models`` (HTTP ``403 model_not_in_mask`` if a call names any
     model outside the harness's mask).
  2. Active context ceiling ``W`` on all generative LLM calls (HTTP ``400 context_length_exceeded``).
  3. Isolated per-model prefix tries (``PartitionedPrefixTracker``) so distinct models never share
     or break each other's prefix-reuse state, with zero prefix reuse credited to embeddings.
"""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
import urllib.error
import urllib.request
from typing import Any, Callable, Iterable, Mapping, Optional

from .causal_work import PartitionedPrefixTracker, aggregate_causal_work, canonical_tokenize
from .types import CallRecord, CausalWork

LocalUpstreamHandler = Callable[
    [str, Mapping[str, Any], Mapping[str, str]],
    tuple[int, Mapping[str, Any] | bytes] | tuple[int, Mapping[str, Any] | bytes, str],
]

_INFERENCE_PATH_TOKENS = (
    "/chat/completions",
    "/completions",
    "/responses",
    "/messages",
    "/embeddings",
    ":generatecontent",
    ":streamgeneratecontent",
)


def is_inference_path(path: str) -> bool:
    """True for model inference/embedding endpoints; excludes metadata probes such as /api/show."""
    clean = path.split("?", 1)[0].rstrip("/").lower()
    return any(clean.endswith(suffix) or suffix in clean for suffix in _INFERENCE_PATH_TOKENS)


def canonicalize_request_prefix(payload: Mapping[str, Any]) -> str:
    """Serialize ordered prompt prefix (tools, system prompt, message history) deterministically."""
    parts: list[str] = []

    tools = payload.get("tools")
    if tools:
        parts.append("[TOOLS]\n" + json.dumps(tools, sort_keys=True, ensure_ascii=False))

    sys_field = payload.get("system")
    if sys_field:
        parts.append("[SYSTEM]\n" + _flatten_content(sys_field))

    sys_inst = payload.get("systemInstruction")
    if sys_inst:
        parts.append("[SYSTEM]\n" + _flatten_content(sys_inst))

    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, Mapping):
                parts.append(str(msg))
                continue
            role = str(msg.get("role") or "")
            content = _flatten_content(msg.get("content"))
            tool_calls = msg.get("tool_calls")
            tc_str = (
                "\n[TOOL_CALLS]" + json.dumps(tool_calls, sort_keys=True, ensure_ascii=False)
                if tool_calls
                else ""
            )
            tcid = msg.get("tool_call_id")
            id_str = f"<{tcid}>" if tcid else ""
            parts.append(f"[{role}{id_str}]\n{content}{tc_str}")

    if "input" in payload and not messages:
        parts.append("[INPUT]\n" + _flatten_content(payload["input"]))
    if "contents" in payload and not messages:
        parts.append("[CONTENTS]\n" + _flatten_content(payload["contents"]))

    return "\n\n".join(parts)


def _flatten_content(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        chunks: list[str] = []
        for item in val:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, Mapping):
                if "text" in item and isinstance(item["text"], str):
                    chunks.append(item["text"])
                else:
                    chunks.append(json.dumps(item, sort_keys=True, ensure_ascii=False))
            else:
                chunks.append(str(item))
        return "\n".join(chunks)
    if isinstance(val, Mapping):
        if "text" in val and isinstance(val["text"], str):
            return val["text"]
        if "parts" in val:
            return _flatten_content(val["parts"])
        return json.dumps(val, sort_keys=True, ensure_ascii=False)
    return str(val)


def extract_output_text(response_body: Mapping[str, Any]) -> str:
    """Extract assistant output text across OpenAI, Anthropic, and Gemini JSON response formats."""
    choices = response_body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            msg = first.get("message")
            if isinstance(msg, Mapping):
                text = _flatten_content(msg.get("content"))
                if msg.get("tool_calls"):
                    text += "\n" + json.dumps(msg["tool_calls"], sort_keys=True, ensure_ascii=False)
                return text
            if isinstance(first.get("text"), str):
                return first["text"]
    content = response_body.get("content")
    if isinstance(content, list):
        return _flatten_content(content)
    candidates = response_body.get("candidates")
    if isinstance(candidates, list) and candidates:
        cand0 = candidates[0]
        if isinstance(cand0, Mapping):
            return _flatten_content(cand0.get("content"))
    if isinstance(response_body.get("output_text"), str):
        return response_body["output_text"]
    return ""


def extract_provider_usage(response_body: Mapping[str, Any]) -> dict[str, int]:
    """Extract verbatim integer token counters from provider usage metadata."""
    raw = response_body.get("usage") or response_body.get("usageMetadata") or {}
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(v, int) and not isinstance(v, bool):
            out[str(k)] = v
        elif isinstance(v, Mapping):
            for sk, sv in v.items():
                if isinstance(sv, int) and not isinstance(sv, bool):
                    out[f"{k}.{sk}"] = sv
    return out


def extract_sse_output_and_usage(sse_bytes: bytes) -> tuple[str, dict[str, int]]:
    """Extract concatenated generated text and verbatim usage counters from SSE streams."""
    text_parts: list[str] = []
    usage: dict[str, int] = {}
    for raw_line in sse_bytes.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            evt = json.loads(data_str)
        except Exception:
            continue
        if not isinstance(evt, Mapping):
            continue
        choices = evt.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                delta = first.get("delta")
                if isinstance(delta, Mapping):
                    if isinstance(delta.get("content"), str):
                        text_parts.append(delta["content"])
                    if delta.get("tool_calls"):
                        text_parts.append(json.dumps(delta["tool_calls"], sort_keys=True, ensure_ascii=False))
        if evt.get("type") == "content_block_delta":
            delta = evt.get("delta")
            if isinstance(delta, Mapping):
                for key in ("text", "partial_json", "thinking"):
                    if isinstance(delta.get(key), str):
                        text_parts.append(delta[key])
        if evt.get("type") == "message_start" and isinstance(evt.get("message"), Mapping):
            usage.update(extract_provider_usage(evt["message"]))
        candidates = evt.get("candidates")
        if isinstance(candidates, list) and candidates:
            cand0 = candidates[0]
            if isinstance(cand0, Mapping):
                part_text = _flatten_content(cand0.get("content"))
                if part_text:
                    text_parts.append(part_text)
        evt_usage = extract_provider_usage(evt)
        if evt_usage:
            usage.update(evt_usage)
    return "".join(text_parts), usage


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WireMeteringProxy:
    """Local HTTP proxy enforcing ``allowed_models`` and ceiling ``W``, metering per-model work."""

    def __init__(
        self,
        *,
        window_ceiling_tokens: int = 0,
        upstream_url: Optional[str] = None,
        local_handler: Optional[LocalUpstreamHandler] = None,
        allowed_models: Optional[Iterable[str]] = None,
        timeout_seconds: float = 180.0,
    ) -> None:
        if not upstream_url and local_handler is None:
            raise ValueError("WireMeteringProxy requires either upstream_url or local_handler")
        self.window_ceiling_tokens = max(0, int(window_ceiling_tokens))
        self.upstream_url = (upstream_url or "").rstrip("/")
        self.local_handler = local_handler
        self.allowed_models: Optional[frozenset[str]] = (
            frozenset(allowed_models) if allowed_models is not None else None
        )
        self.timeout_seconds = float(timeout_seconds)

        self._lock = threading.Lock()
        self._tries = PartitionedPrefixTracker()
        self._calls: list[CallRecord] = []
        self._session_idx = 0
        self._turn_idx = 0
        self._server: Optional[_ThreadedHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("WireMeteringProxy is not started")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def set_coordinates(self, *, session_idx: int, turn_idx: int) -> None:
        with self._lock:
            self._session_idx = int(session_idx)
            self._turn_idx = int(turn_idx)

    def reset_meter(self) -> None:
        with self._lock:
            self._tries.clear()
            self._calls.clear()

    def records(self) -> tuple[CallRecord, ...]:
        with self._lock:
            return tuple(self._calls)

    def causal_work(self) -> CausalWork:
        return aggregate_causal_work(self.records())

    def start(self) -> "WireMeteringProxy":
        proxy = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                clean = self.path.split("?", 1)[0].rstrip("/")
                if clean == "/health":
                    body = json.dumps({"ok": True, "calls": len(proxy.records())}).encode("utf-8")
                    self._send_json(200, body)
                    return
                if clean.endswith("/models") and proxy.window_ceiling_tokens > 0:
                    model_ids = sorted(proxy.allowed_models) if proxy.allowed_models else ["memoggery-proxy"]
                    body = json.dumps(
                        {
                            "object": "list",
                            "data": [{"id": mid, "context_length": proxy.window_ceiling_tokens} for mid in model_ids],
                        }
                    ).encode("utf-8")
                    self._send_json(200, body)
                    return
                self._send_json(404, b'{"error":{"message":"not found"}}')

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw_bytes.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, json.dumps({"error": {"message": f"invalid json: {exc}"}}).encode("utf-8"))
                    return

                clean = self.path.split("?", 1)[0].rstrip("/")
                if not is_inference_path(clean):
                    if clean.endswith("/api/show") and proxy.window_ceiling_tokens > 0:
                        info = {"parameters": f"num_ctx {proxy.window_ceiling_tokens}"}
                        self._send_json(200, json.dumps(info).encode("utf-8"))
                        return
                    self._send_json(404, b'{"error":{"message":"non-inference endpoint"}}')
                    return

                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                status, content_type, resp_bytes = proxy._handle_inference_post(self.path, payload, headers_lower)
                self._send_bytes(status, resp_bytes, content_type=content_type)

            def _send_json(self, status: int, body: bytes) -> None:
                self._send_bytes(status, body, content_type="application/json")

            def _send_bytes(self, status: int, body: bytes, *, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        self._server = _ThreadedHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "WireMeteringProxy":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _detect_lane(self, path: str) -> str:
        return "embed" if "embed" in path.lower() else "gen"

    def _handle_inference_post(
        self,
        path: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> tuple[int, str, bytes]:
        canonical_text = canonicalize_request_prefix(payload)
        in_tokens = canonical_tokenize(canonical_text)
        in_len = len(in_tokens)
        lane = self._detect_lane(path)
        model_id = str(payload.get("model") or "")

        # Enforce model access mask on every inference request.
        if self.allowed_models is not None and model_id not in self.allowed_models:
            with self._lock:
                self._calls.append(
                    CallRecord(
                        call_idx=len(self._calls),
                        session_idx=self._session_idx,
                        turn_idx=self._turn_idx,
                        model_id=model_id,
                        lane=lane,
                        input_tokens=in_len,
                        tree_lcp_tokens=0,
                        linear_lcp_tokens=0,
                        output_tokens=0,
                        mask_rejected=True,
                        provider_usage={},
                    )
                )
            err = {
                "error": {
                    "type": "permission_error",
                    "code": "model_not_in_mask",
                    "message": (
                        f"Model {model_id!r} is outside allowed model_mask={sorted(self.allowed_models)!r}."
                    ),
                }
            }
            return 403, "application/json", json.dumps(err).encode("utf-8")

        # Enforce active context ceiling W on all generative calls.
        if self.window_ceiling_tokens > 0 and lane != "embed" and in_len > self.window_ceiling_tokens:
            with self._lock:
                self._calls.append(
                    CallRecord(
                        call_idx=len(self._calls),
                        session_idx=self._session_idx,
                        turn_idx=self._turn_idx,
                        model_id=model_id,
                        lane=lane,
                        input_tokens=in_len,
                        tree_lcp_tokens=0,
                        linear_lcp_tokens=0,
                        output_tokens=0,
                        overflow_rejected=True,
                        provider_usage={},
                    )
                )
            err = {
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "message": (
                        f"Active context ceiling exceeded: request has {in_len} canonical tokens "
                        f"but ceiling W={self.window_ceiling_tokens}."
                    ),
                }
            }
            return 400, "application/json", json.dumps(err).encode("utf-8")

        status, content_type, resp_bytes = self._forward(path, payload, headers)

        if "text/event-stream" in content_type.lower():
            out_text, provider_usage = extract_sse_output_and_usage(resp_bytes)
        else:
            try:
                resp_dict = json.loads(resp_bytes.decode("utf-8"))
                out_text = extract_output_text(resp_dict) if isinstance(resp_dict, Mapping) else ""
                provider_usage = extract_provider_usage(resp_dict) if isinstance(resp_dict, Mapping) else {}
            except Exception:
                out_text, provider_usage = "", {}
        out_len = len(canonical_tokenize(out_text))

        with self._lock:
            if lane == "embed":
                tree_lcp, linear_lcp = 0, 0
            else:
                tree_lcp, linear_lcp = self._tries.observe(model_id, in_tokens)
            self._calls.append(
                CallRecord(
                    call_idx=len(self._calls),
                    session_idx=self._session_idx,
                    turn_idx=self._turn_idx,
                    model_id=model_id,
                    lane=lane,
                    input_tokens=in_len,
                    tree_lcp_tokens=tree_lcp,
                    linear_lcp_tokens=linear_lcp,
                    output_tokens=out_len,
                    overflow_rejected=False,
                    mask_rejected=False,
                    provider_usage=provider_usage,
                )
            )

        return status, content_type, resp_bytes

    def _forward(
        self,
        path: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> tuple[int, str, bytes]:
        if self.local_handler is not None:
            res = self.local_handler(path, payload, headers)
            if len(res) == 3:
                status, body, content_type = res
            else:
                status, body = res
                content_type = "application/json"
            if isinstance(body, bytes):
                return int(status), content_type, body
            return int(status), content_type, json.dumps(body).encode("utf-8")

        url = self.upstream_url + path
        fwd_headers = {"Content-Type": "application/json"}
        for key in ("authorization", "x-api-key", "anthropic-version", "anthropic-beta", "x-goog-api-key", "accept"):
            if key in headers:
                fwd_headers[key] = headers[key]
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=fwd_headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                ct = resp.headers.get("Content-Type") or "application/json"
                return int(resp.status), ct, resp.read()
        except urllib.error.HTTPError as exc:
            ct = exc.headers.get("Content-Type") if exc.headers else "application/json"
            return int(exc.code), (ct or "application/json"), exc.read()
