#!/usr/bin/env python3
"""Codex desktop control via a local Farfield sidecar."""

from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urlsplit, urlunsplit

import requests

from hermes_cli.config import load_config
from tools.environments.local import _HERMES_PROVIDER_ENV_FORCE_PREFIX
from tools.process_registry import process_registry
from tools.registry import registry, tool_result


DEFAULT_BASE_URL = "http://127.0.0.1:4311"
DEFAULT_START_COMMAND = "pnpm --filter @farfield/server dev"
DEFAULT_STARTUP_TIMEOUT_SECONDS = 20
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30
SIDECAR_TASK_ID = "codex_remote_sidecar"
SIDECAR_SESSION_KEY = "codex_remote_sidecar"
HEALTH_PATH = "/api/health"


@dataclass(frozen=True)
class BridgeContext:
    base_url: str
    autostarted: bool = False
    process_session_id: Optional[str] = None


@dataclass(frozen=True)
class CodexRemoteConfig:
    enabled: bool
    base_url: str
    project_dir: str
    autostart: bool
    start_command: str
    startup_timeout_seconds: int
    request_timeout_seconds: int


class BridgeSetupError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        details: Optional[dict[str, Any]] = None,
        bridge: Optional[BridgeContext] = None,
    ) -> None:
        super().__init__(message)
        self.details = details or {}
        self.bridge = bridge


class FarfieldHttpError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        http_status: Optional[int] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.details = details or {}


def _as_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _canonicalize_base_url(raw_value: Any) -> str:
    raw = str(raw_value or "").strip() or DEFAULT_BASE_URL
    if "://" not in raw:
        raw = f"http://{raw}"

    parsed = urlsplit(raw)
    if parsed.scheme != "http":
        raise BridgeSetupError(
            "codex_remote.base_url must use plain http over loopback.",
            details={"base_url": raw},
        )

    host = (parsed.hostname or "").strip().lower()
    if host not in {"127.0.0.1", "localhost"}:
        raise BridgeSetupError(
            "codex_remote.base_url must point to 127.0.0.1 or localhost.",
            details={"base_url": raw},
        )

    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise BridgeSetupError(
            "codex_remote.base_url must not include a path, query string, or fragment.",
            details={"base_url": raw},
        )

    port = parsed.port or 4311
    return urlunsplit(("http", f"{host}:{port}", "", "", ""))


def _looks_like_farfield_repo(path_value: Any) -> bool:
    raw = str(path_value or "").strip()
    if not raw:
        return False
    try:
        candidate = Path(raw).expanduser().resolve()
    except (OSError, RuntimeError):
        return False

    return (
        candidate.is_dir()
        and (candidate / "package.json").is_file()
        and (candidate / "apps" / "server" / "package.json").is_file()
    )


def _discover_farfield_project_dir(configured_project_dir: Any) -> str:
    raw_configured = str(configured_project_dir or "").strip()
    if raw_configured:
        return raw_configured

    candidates: list[str] = []

    messaging_cwd = str(os.environ.get("MESSAGING_CWD", "") or "").strip()
    if messaging_cwd:
        candidates.append(messaging_cwd)
        candidates.append(str(Path(messaging_cwd) / "farfield"))

    current_cwd = str(os.getcwd() or "").strip()
    if current_cwd:
        candidates.append(current_cwd)
        candidates.append(str(Path(current_cwd) / "farfield"))

    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if _looks_like_farfield_repo(candidate):
            return candidate

    return ""


def _load_codex_remote_config() -> CodexRemoteConfig:
    cfg = {}
    try:
        cfg = load_config().get("codex_remote", {}) or {}
    except Exception:
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}

    project_dir = _discover_farfield_project_dir(cfg.get("project_dir", ""))
    enabled = bool(cfg.get("enabled", False)) or bool(project_dir)

    return CodexRemoteConfig(
        enabled=enabled,
        base_url=_canonicalize_base_url(cfg.get("base_url", "")),
        project_dir=project_dir,
        autostart=bool(cfg.get("autostart", True)),
        start_command=str(cfg.get("start_command", "") or "").strip() or DEFAULT_START_COMMAND,
        startup_timeout_seconds=_as_int(
            cfg.get("startup_timeout_seconds"),
            DEFAULT_STARTUP_TIMEOUT_SECONDS,
        ),
        request_timeout_seconds=_as_int(
            cfg.get("request_timeout_seconds"),
            DEFAULT_REQUEST_TIMEOUT_SECONDS,
        ),
    )


def check_codex_remote_requirements() -> bool:
    try:
        cfg = load_config().get("codex_remote", {}) or {}
    except Exception:
        return False
    if not isinstance(cfg, dict):
        return False
    return bool(cfg.get("enabled", False)) or bool(_discover_farfield_project_dir(cfg.get("project_dir", "")))


class SidecarManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._managed_process_session_id: Optional[str] = None

    def _bridge(self, config: CodexRemoteConfig, *, autostarted: bool = False) -> BridgeContext:
        return BridgeContext(
            base_url=config.base_url,
            autostarted=autostarted,
            process_session_id=self._managed_process_session_id,
        )

    def _healthcheck(self, base_url: str, timeout_seconds: int) -> tuple[bool, Optional[str]]:
        try:
            response = requests.get(
                f"{base_url}{HEALTH_PATH}",
                timeout=min(timeout_seconds, 3),
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            return False, str(exc)

        if response.status_code == 200:
            return True, None
        return False, f"HTTP {response.status_code}"

    def _session_details(self, session_id: Optional[str]) -> dict[str, Any]:
        if not session_id:
            return {}
        session = process_registry.get(session_id)
        if session is None:
            return {"process_session_id": session_id, "process_status": "not_found"}
        output_tail = ""
        with session._lock:
            output_tail = (session.output_buffer or "")[-4000:]
        return {
            "process_session_id": session.id,
            "process_status": "exited" if session.exited else "running",
            "exit_code": session.exit_code,
            "command": session.command,
            "cwd": session.cwd,
            "output_tail": output_tail,
        }

    def _resolve_project_dir(self, config: CodexRemoteConfig, bridge: BridgeContext) -> Path:
        if not config.project_dir:
            raise BridgeSetupError(
                "codex_remote.project_dir is required before Hermes can autostart Farfield.",
                details={"expected_repo_marker": "apps/server/package.json"},
                bridge=bridge,
            )

        project_dir = Path(config.project_dir).expanduser().resolve()
        if not project_dir.exists() or not project_dir.is_dir():
            raise BridgeSetupError(
                "codex_remote.project_dir does not exist or is not a directory.",
                details={"project_dir": str(project_dir)},
                bridge=bridge,
            )

        package_json = project_dir / "package.json"
        server_package_json = project_dir / "apps" / "server" / "package.json"
        if not package_json.is_file() or not server_package_json.is_file():
            raise BridgeSetupError(
                "codex_remote.project_dir must point at the Farfield repository root.",
                details={
                    "project_dir": str(project_dir),
                    "required_files": [str(package_json), str(server_package_json)],
                },
                bridge=bridge,
            )

        if config.start_command == DEFAULT_START_COMMAND and not (project_dir / "node_modules").exists():
            raise BridgeSetupError(
                "Farfield dependencies do not appear to be installed. Run `pnpm install` in codex_remote.project_dir first.",
                details={"project_dir": str(project_dir)},
                bridge=bridge,
            )

        return project_dir

    def _build_spawn_env(self, config: CodexRemoteConfig) -> dict[str, str]:
        parsed = urlsplit(config.base_url)
        env_vars = {
            "HOST": "127.0.0.1",
            "PORT": str(parsed.port or 4311),
        }
        for key in ("CODEX_CLI_PATH", "CODEX_IPC_SOCKET"):
            value = os.environ.get(key)
            if value:
                env_vars[f"{_HERMES_PROVIDER_ENV_FORCE_PREFIX}{key}"] = value
        return env_vars

    def _start_sidecar(self, config: CodexRemoteConfig, bridge: BridgeContext) -> BridgeContext:
        project_dir = self._resolve_project_dir(config, bridge)
        if config.start_command == DEFAULT_START_COMMAND:
            pnpm_path = shutil.which("pnpm") or shutil.which("pnpm.cmd")
            if not pnpm_path:
                raise BridgeSetupError(
                    "pnpm is not available on PATH, so Hermes cannot autostart Farfield.",
                    details={"project_dir": str(project_dir)},
                    bridge=bridge,
                )

        session = process_registry.spawn_local(
            config.start_command,
            cwd=str(project_dir),
            task_id=SIDECAR_TASK_ID,
            session_key=SIDECAR_SESSION_KEY,
            env_vars=self._build_spawn_env(config),
        )
        self._managed_process_session_id = session.id
        return BridgeContext(
            base_url=config.base_url,
            autostarted=True,
            process_session_id=session.id,
        )

    def _wait_for_health(self, config: CodexRemoteConfig, bridge: BridgeContext) -> BridgeContext:
        deadline = time.monotonic() + config.startup_timeout_seconds
        last_error: Optional[str] = None

        while time.monotonic() < deadline:
            healthy, error = self._healthcheck(config.base_url, config.request_timeout_seconds)
            if healthy:
                return bridge
            last_error = error

            session_id = bridge.process_session_id
            if session_id:
                session = process_registry.get(session_id)
                if session is not None and session.exited:
                    details = self._session_details(session_id)
                    if last_error:
                        details["last_health_error"] = last_error
                    raise BridgeSetupError(
                        "Farfield sidecar exited before it became healthy.",
                        details=details,
                        bridge=bridge,
                    )

            time.sleep(0.5)

        details = self._session_details(bridge.process_session_id)
        if last_error:
            details["last_health_error"] = last_error
        raise BridgeSetupError(
            "Timed out waiting for the Farfield sidecar health endpoint.",
            details=details,
            bridge=bridge,
        )

    def ensure_bridge_ready(self) -> BridgeContext:
        config = _load_codex_remote_config()
        with self._lock:
            if not config.enabled:
                raise BridgeSetupError(
                    "codex_remote is disabled in config.yaml.",
                    details={"config_key": "codex_remote.enabled"},
                )

            bridge = self._bridge(config)

            healthy, _ = self._healthcheck(config.base_url, config.request_timeout_seconds)
            if healthy:
                return bridge

            if bridge.process_session_id:
                session = process_registry.get(bridge.process_session_id)
                if session is not None and not session.exited:
                    return self._wait_for_health(config, bridge)

            if not config.autostart:
                raise BridgeSetupError(
                    "Farfield is not reachable at codex_remote.base_url and autostart is disabled.",
                    details={"base_url": config.base_url},
                    bridge=bridge,
                )

            bridge = self._start_sidecar(config, bridge)
            return self._wait_for_health(config, bridge)


class FarfieldHttpClient:
    def __init__(self, bridge: BridgeContext, request_timeout_seconds: int) -> None:
        self._bridge = bridge
        self._timeout = request_timeout_seconds

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        json_body: Any = None,
    ) -> Any:
        url = f"{self._bridge.base_url}{path}"
        try:
            response = requests.request(
                method,
                url,
                params=params,
                json=json_body,
                timeout=self._timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise FarfieldHttpError(
                f"Failed to reach the Farfield bridge: {exc}",
                details={"method": method, "url": url},
            ) from exc

        try:
            payload = response.json()
        except ValueError:
            payload = response.text

        if 200 <= response.status_code < 300:
            if isinstance(payload, (dict, list)):
                return payload
            raise FarfieldHttpError(
                "Farfield returned a non-JSON success response.",
                http_status=response.status_code,
                details={"method": method, "url": url, "body": payload},
            )

        message = None
        if isinstance(payload, dict):
            message = payload.get("error") or payload.get("message")
        if not message:
            message = f"Farfield returned HTTP {response.status_code}."

        raise FarfieldHttpError(
            str(message),
            http_status=response.status_code,
            details={"method": method, "url": url, "body": payload},
        )

    def get_health(self) -> Any:
        return self._request("GET", "/api/health")

    def list_threads(
        self,
        *,
        limit: int,
        archived: bool,
        all_pages: bool,
        max_pages: int,
        cursor: Optional[str],
    ) -> Any:
        params = {
            "limit": limit,
            "archived": str(bool(archived)).lower(),
            "all": str(bool(all_pages)).lower(),
            "maxPages": max_pages,
        }
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/api/threads", params=params)

    def read_thread(self, thread_id: str, *, include_turns: bool) -> Any:
        params = {"includeTurns": str(bool(include_turns)).lower()}
        return self._request("GET", f"/api/threads/{quote(thread_id, safe='')}", params=params)

    def read_live_state(self, thread_id: str) -> Any:
        return self._request("GET", f"/api/threads/{quote(thread_id, safe='')}/live-state")

    def read_stream_events(self, thread_id: str, *, limit: int) -> Any:
        params = {"limit": limit}
        return self._request(
            "GET",
            f"/api/threads/{quote(thread_id, safe='')}/stream-events",
            params=params,
        )

    def list_models(self, *, limit: int) -> Any:
        return self._request("GET", "/api/models", params={"limit": limit})

    def list_collaboration_modes(self) -> Any:
        return self._request("GET", "/api/collaboration-modes")

    def start_thread(self, **kwargs: Any) -> Any:
        return self._request("POST", "/api/threads", json_body=kwargs)

    def send_message(self, thread_id: str, **kwargs: Any) -> Any:
        return self._request(
            "POST",
            f"/api/threads/{quote(thread_id, safe='')}/messages",
            json_body=kwargs,
        )

    def set_collaboration_mode(self, thread_id: str, **kwargs: Any) -> Any:
        return self._request(
            "POST",
            f"/api/threads/{quote(thread_id, safe='')}/collaboration-mode",
            json_body=kwargs,
        )

    def submit_user_input(self, thread_id: str, **kwargs: Any) -> Any:
        return self._request(
            "POST",
            f"/api/threads/{quote(thread_id, safe='')}/user-input",
            json_body=kwargs,
        )

    def interrupt(self, thread_id: str, **kwargs: Any) -> Any:
        return self._request(
            "POST",
            f"/api/threads/{quote(thread_id, safe='')}/interrupt",
            json_body=kwargs,
        )


_SIDECAR_MANAGER = SidecarManager()


def _bridge_dict(bridge: Optional[BridgeContext]) -> dict[str, Any]:
    if bridge is None:
        bridge = BridgeContext(base_url=_canonicalize_base_url(""))
    return {
        "base_url": bridge.base_url,
        "autostarted": bridge.autostarted,
        "process_session_id": bridge.process_session_id,
    }


def _success_result(bridge: BridgeContext, data: Any) -> dict[str, Any]:
    return {
        "success": True,
        "bridge": _bridge_dict(bridge),
        "data": data,
    }


def _failure_result(
    bridge: Optional[BridgeContext],
    message: str,
    *,
    http_status: Optional[int] = None,
    details: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    return {
        "success": False,
        "error": str(message),
        "http_status": http_status,
        "bridge": _bridge_dict(bridge),
        "details": details or {},
    }


def _execute(operation) -> dict[str, Any]:
    bridge: Optional[BridgeContext] = None
    try:
        config = _load_codex_remote_config()
        bridge = _SIDECAR_MANAGER.ensure_bridge_ready()
        client = FarfieldHttpClient(bridge, config.request_timeout_seconds)
        return _success_result(bridge, operation(client))
    except BridgeSetupError as exc:
        return _failure_result(
            bridge or exc.bridge,
            str(exc),
            details=exc.details,
        )
    except FarfieldHttpError as exc:
        return _failure_result(
            bridge,
            str(exc),
            http_status=exc.http_status,
            details=exc.details,
        )
    except Exception as exc:
        return _failure_result(
            bridge,
            f"Unexpected codex_remote failure: {type(exc).__name__}: {exc}",
        )


def _compact_dict(**kwargs: Any) -> dict[str, Any]:
    return {key: value for key, value in kwargs.items() if value is not None}


def codex_status() -> dict[str, Any]:
    return _execute(lambda client: client.get_health())


def codex_list_threads(
    *,
    limit: int = 80,
    archived: bool = False,
    all_pages: bool = False,
    max_pages: int = 20,
    cursor: Optional[str] = None,
) -> dict[str, Any]:
    return _execute(
        lambda client: client.list_threads(
            limit=limit,
            archived=archived,
            all_pages=all_pages,
            max_pages=max_pages,
            cursor=cursor,
        )
    )


def codex_get_thread_state(
    *,
    thread_id: str,
    include_turns: bool = True,
    include_stream_events: bool = False,
    event_limit: int = 60,
) -> dict[str, Any]:
    def _run(client: FarfieldHttpClient) -> Any:
        thread = client.read_thread(thread_id, include_turns=include_turns)
        if not include_stream_events:
            return thread
        return {
            "thread": thread,
            "live_state": client.read_live_state(thread_id),
            "stream_events": client.read_stream_events(thread_id, limit=event_limit),
        }

    return _execute(_run)


def codex_list_models(*, limit: int = 100) -> dict[str, Any]:
    return _execute(lambda client: client.list_models(limit=limit))


def codex_list_collaboration_modes() -> dict[str, Any]:
    return _execute(lambda client: client.list_collaboration_modes())


def codex_start_thread(
    *,
    cwd: Optional[str] = None,
    model: Optional[str] = None,
    model_provider: Optional[str] = None,
    personality: Optional[str] = None,
    sandbox: Optional[str] = None,
    approval_policy: Optional[str] = None,
    ephemeral: Optional[bool] = None,
) -> dict[str, Any]:
    body = _compact_dict(
        cwd=cwd,
        model=model,
        modelProvider=model_provider,
        personality=personality,
        sandbox=sandbox,
        approvalPolicy=approval_policy,
        ephemeral=ephemeral,
    )
    return _execute(lambda client: client.start_thread(**body))


def codex_send_message(
    *,
    thread_id: str,
    text: str,
    owner_client_id: Optional[str] = None,
    cwd: Optional[str] = None,
    is_steering: bool = False,
) -> dict[str, Any]:
    body = _compact_dict(
        ownerClientId=owner_client_id,
        text=text,
        cwd=cwd,
        isSteering=is_steering,
    )
    return _execute(lambda client: client.send_message(thread_id, **body))


def codex_set_collaboration_mode(
    *,
    thread_id: str,
    collaboration_mode: dict[str, Any],
    owner_client_id: Optional[str] = None,
) -> dict[str, Any]:
    body = _compact_dict(
        ownerClientId=owner_client_id,
        collaborationMode=collaboration_mode,
    )
    return _execute(lambda client: client.set_collaboration_mode(thread_id, **body))


def codex_submit_user_input(
    *,
    thread_id: str,
    request_id: int,
    response: dict[str, Any],
    owner_client_id: Optional[str] = None,
) -> dict[str, Any]:
    body = _compact_dict(
        ownerClientId=owner_client_id,
        requestId=request_id,
        response=response,
    )
    return _execute(lambda client: client.submit_user_input(thread_id, **body))


def codex_interrupt(
    *,
    thread_id: str,
    owner_client_id: Optional[str] = None,
) -> dict[str, Any]:
    body = _compact_dict(ownerClientId=owner_client_id)
    return _execute(lambda client: client.interrupt(thread_id, **body))


def _handler_from_result(result: dict[str, Any]) -> str:
    return tool_result(result)


CODEX_STATUS_SCHEMA = {
    "name": "codex_status",
    "description": "Check Hermes' Farfield bridge status and return the Farfield /api/health payload.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}

CODEX_LIST_THREADS_SCHEMA = {
    "name": "codex_list_threads",
    "description": "List Codex desktop threads through the local Farfield sidecar.",
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "minimum": 1, "default": 80},
            "archived": {"type": "boolean", "default": False},
            "all_pages": {"type": "boolean", "default": False},
            "max_pages": {"type": "integer", "minimum": 1, "default": 20},
            "cursor": {"type": "string"},
        },
        "additionalProperties": False,
    },
}

CODEX_GET_THREAD_STATE_SCHEMA = {
    "name": "codex_get_thread_state",
    "description": "Read one Codex thread, optionally including live-state and recent stream events.",
    "parameters": {
        "type": "object",
        "properties": {
            "thread_id": {"type": "string"},
            "include_turns": {"type": "boolean", "default": True},
            "include_stream_events": {"type": "boolean", "default": False},
            "event_limit": {"type": "integer", "minimum": 1, "default": 60},
        },
        "required": ["thread_id"],
        "additionalProperties": False,
    },
}

CODEX_LIST_MODELS_SCHEMA = {
    "name": "codex_list_models",
    "description": "List models exposed by Codex app-server through Farfield.",
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "minimum": 1, "default": 100},
        },
        "additionalProperties": False,
    },
}

CODEX_LIST_COLLABORATION_MODES_SCHEMA = {
    "name": "codex_list_collaboration_modes",
    "description": "List Codex collaboration modes through Farfield.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}

CODEX_START_THREAD_SCHEMA = {
    "name": "codex_start_thread",
    "description": "Start a new Codex thread through Farfield.",
    "parameters": {
        "type": "object",
        "properties": {
            "cwd": {"type": "string"},
            "model": {"type": "string"},
            "model_provider": {"type": "string"},
            "personality": {"type": "string"},
            "sandbox": {"type": "string"},
            "approval_policy": {"type": "string"},
            "ephemeral": {"type": "boolean"},
        },
        "additionalProperties": False,
    },
}

CODEX_SEND_MESSAGE_SCHEMA = {
    "name": "codex_send_message",
    "description": "Send a message into an existing Codex thread through Farfield.",
    "parameters": {
        "type": "object",
        "properties": {
            "thread_id": {"type": "string"},
            "text": {"type": "string"},
            "owner_client_id": {"type": "string"},
            "cwd": {"type": "string"},
            "is_steering": {"type": "boolean", "default": False},
        },
        "required": ["thread_id", "text"],
        "additionalProperties": False,
    },
}

CODEX_SET_COLLABORATION_MODE_SCHEMA = {
    "name": "codex_set_collaboration_mode",
    "description": "Set the collaboration mode for a Codex thread through Farfield.",
    "parameters": {
        "type": "object",
        "properties": {
            "thread_id": {"type": "string"},
            "collaboration_mode": {
                "type": "object",
                "additionalProperties": True,
                "description": "Opaque collaboration mode payload forwarded to Farfield.",
            },
            "owner_client_id": {"type": "string"},
        },
        "required": ["thread_id", "collaboration_mode"],
        "additionalProperties": False,
    },
}

CODEX_SUBMIT_USER_INPUT_SCHEMA = {
    "name": "codex_submit_user_input",
    "description": "Submit a pending user-input response for a Codex thread through Farfield.",
    "parameters": {
        "type": "object",
        "properties": {
            "thread_id": {"type": "string"},
            "request_id": {"type": "integer", "minimum": 0},
            "response": {
                "type": "object",
                "additionalProperties": True,
                "description": "Opaque response payload forwarded to Farfield.",
            },
            "owner_client_id": {"type": "string"},
        },
        "required": ["thread_id", "request_id", "response"],
        "additionalProperties": False,
    },
}

CODEX_INTERRUPT_SCHEMA = {
    "name": "codex_interrupt",
    "description": "Interrupt the active turn for a Codex thread through Farfield.",
    "parameters": {
        "type": "object",
        "properties": {
            "thread_id": {"type": "string"},
            "owner_client_id": {"type": "string"},
        },
        "required": ["thread_id"],
        "additionalProperties": False,
    },
}


registry.register(
    name="codex_status",
    toolset="codex_remote",
    schema=CODEX_STATUS_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(codex_status()),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_list_threads",
    toolset="codex_remote",
    schema=CODEX_LIST_THREADS_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(
        codex_list_threads(
            limit=int(args.get("limit", 80)),
            archived=bool(args.get("archived", False)),
            all_pages=bool(args.get("all_pages", False)),
            max_pages=int(args.get("max_pages", 20)),
            cursor=args.get("cursor"),
        )
    ),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_get_thread_state",
    toolset="codex_remote",
    schema=CODEX_GET_THREAD_STATE_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(
        codex_get_thread_state(
            thread_id=args.get("thread_id", ""),
            include_turns=bool(args.get("include_turns", True)),
            include_stream_events=bool(args.get("include_stream_events", False)),
            event_limit=int(args.get("event_limit", 60)),
        )
    ),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_list_models",
    toolset="codex_remote",
    schema=CODEX_LIST_MODELS_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(
        codex_list_models(limit=int(args.get("limit", 100)))
    ),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_list_collaboration_modes",
    toolset="codex_remote",
    schema=CODEX_LIST_COLLABORATION_MODES_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(codex_list_collaboration_modes()),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_start_thread",
    toolset="codex_remote",
    schema=CODEX_START_THREAD_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(
        codex_start_thread(
            cwd=args.get("cwd"),
            model=args.get("model"),
            model_provider=args.get("model_provider"),
            personality=args.get("personality"),
            sandbox=args.get("sandbox"),
            approval_policy=args.get("approval_policy"),
            ephemeral=args.get("ephemeral"),
        )
    ),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_send_message",
    toolset="codex_remote",
    schema=CODEX_SEND_MESSAGE_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(
        codex_send_message(
            thread_id=args.get("thread_id", ""),
            text=args.get("text", ""),
            owner_client_id=args.get("owner_client_id"),
            cwd=args.get("cwd"),
            is_steering=bool(args.get("is_steering", False)),
        )
    ),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_set_collaboration_mode",
    toolset="codex_remote",
    schema=CODEX_SET_COLLABORATION_MODE_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(
        codex_set_collaboration_mode(
            thread_id=args.get("thread_id", ""),
            collaboration_mode=args.get("collaboration_mode", {}),
            owner_client_id=args.get("owner_client_id"),
        )
    ),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_submit_user_input",
    toolset="codex_remote",
    schema=CODEX_SUBMIT_USER_INPUT_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(
        codex_submit_user_input(
            thread_id=args.get("thread_id", ""),
            request_id=int(args.get("request_id", 0)),
            response=args.get("response", {}),
            owner_client_id=args.get("owner_client_id"),
        )
    ),
    check_fn=check_codex_remote_requirements,
)
registry.register(
    name="codex_interrupt",
    toolset="codex_remote",
    schema=CODEX_INTERRUPT_SCHEMA,
    handler=lambda args, **kw: _handler_from_result(
        codex_interrupt(
            thread_id=args.get("thread_id", ""),
            owner_client_id=args.get("owner_client_id"),
        )
    ),
    check_fn=check_codex_remote_requirements,
)
