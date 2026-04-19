from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from model_tools import get_tool_definitions
from tools.process_registry import ProcessSession

import tools.codex_remote_tool as codex_remote_tool


class _FakeResponse:
    def __init__(self, *, status_code=200, json_data=None, text="", json_error=False):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("not json")
        return self._json_data


def _config(
    *,
    enabled=True,
    base_url="http://127.0.0.1:4311",
    project_dir="",
    autostart=True,
    start_command="",
    startup_timeout_seconds=20,
    request_timeout_seconds=30,
):
    return {
        "codex_remote": {
            "enabled": enabled,
            "base_url": base_url,
            "project_dir": project_dir,
            "autostart": autostart,
            "start_command": start_command,
            "startup_timeout_seconds": startup_timeout_seconds,
            "request_timeout_seconds": request_timeout_seconds,
        }
    }


def _session(session_id: str, *, exited: bool, exit_code=None, command="pnpm dev", cwd="D:/farfield"):
    return ProcessSession(
        id=session_id,
        command=command,
        cwd=cwd,
        exited=exited,
        exit_code=exit_code,
    )


@pytest.fixture
def fresh_sidecar_manager(monkeypatch):
    manager = codex_remote_tool.SidecarManager()
    monkeypatch.setattr(codex_remote_tool, "_SIDECAR_MANAGER", manager)
    return manager


@pytest.fixture
def farfield_repo(tmp_path):
    repo = tmp_path / "farfield"
    (repo / "apps" / "server").mkdir(parents=True)
    (repo / "node_modules").mkdir()
    (repo / "package.json").write_text("{}", encoding="utf-8")
    (repo / "apps" / "server" / "package.json").write_text("{}", encoding="utf-8")
    return repo


class TestCheckFnAndToolVisibility:
    def test_check_fn_only_reads_enabled_flag(self, monkeypatch):
        monkeypatch.setattr(
            codex_remote_tool,
            "load_config",
            lambda: _config(enabled=True, base_url="http://192.168.0.9:4311"),
        )

        assert codex_remote_tool.check_codex_remote_requirements() is True

    def test_direct_call_returns_disabled_setup_error(self, monkeypatch, fresh_sidecar_manager):
        monkeypatch.setattr(codex_remote_tool, "load_config", lambda: _config(enabled=False))

        result = codex_remote_tool.codex_status()

        assert result["success"] is False
        assert "disabled" in result["error"].lower()
        assert result["bridge"]["base_url"] == "http://127.0.0.1:4311"

    def test_tool_definitions_include_codex_tools_without_autostart(self, monkeypatch):
        monkeypatch.setattr(
            codex_remote_tool,
            "load_config",
            lambda: _config(enabled=True, base_url="http://example.com:4311"),
        )
        spawn_mock = MagicMock()
        request_get_mock = MagicMock()
        monkeypatch.setattr(codex_remote_tool.process_registry, "spawn_local", spawn_mock)
        monkeypatch.setattr(codex_remote_tool.requests, "get", request_get_mock)

        tools = get_tool_definitions(enabled_toolsets=["hermes-cli"], quiet_mode=True)
        names = {tool["function"]["name"] for tool in tools}

        assert "codex_status" in names
        assert "codex_send_message" in names
        spawn_mock.assert_not_called()
        request_get_mock.assert_not_called()

    def test_tool_definitions_hide_codex_tools_when_disabled(self, monkeypatch):
        monkeypatch.setattr(codex_remote_tool, "load_config", lambda: _config(enabled=False))

        tools = get_tool_definitions(enabled_toolsets=["hermes-cli"], quiet_mode=True)
        names = {tool["function"]["name"] for tool in tools}

        assert "codex_status" not in names
        assert "codex_send_message" not in names

    def test_farfield_cwd_auto_enables_tools(self, monkeypatch, farfield_repo):
        monkeypatch.setattr(codex_remote_tool, "load_config", lambda: _config(enabled=False, project_dir=""))
        monkeypatch.setattr(codex_remote_tool.os, "getcwd", lambda: str(farfield_repo))

        tools = get_tool_definitions(enabled_toolsets=["hermes-cli"], quiet_mode=True)
        names = {tool["function"]["name"] for tool in tools}

        assert "codex_status" in names
        assert "codex_send_message" in names


class TestSidecarManager:
    def test_healthy_base_url_reuses_existing_bridge(
        self,
        monkeypatch,
        fresh_sidecar_manager,
    ):
        monkeypatch.setattr(codex_remote_tool, "load_config", lambda: _config(enabled=True))
        monkeypatch.setattr(
            codex_remote_tool.requests,
            "get",
            lambda *args, **kwargs: _FakeResponse(status_code=200, json_data={"ok": True}),
        )
        spawn_mock = MagicMock()
        monkeypatch.setattr(codex_remote_tool.process_registry, "spawn_local", spawn_mock)

        bridge = fresh_sidecar_manager.ensure_bridge_ready()

        assert bridge.base_url == "http://127.0.0.1:4311"
        assert bridge.autostarted is False
        assert bridge.process_session_id is None
        spawn_mock.assert_not_called()

    def test_unhealthy_bridge_autostarts_sidecar(
        self,
        monkeypatch,
        fresh_sidecar_manager,
        farfield_repo,
    ):
        monkeypatch.setattr(
            codex_remote_tool,
            "load_config",
            lambda: _config(enabled=True, project_dir=str(farfield_repo)),
        )
        monkeypatch.setenv("CODEX_CLI_PATH", "C:/Codex/codex.exe")
        monkeypatch.setenv("CODEX_IPC_SOCKET", r"\\.\pipe\codex-ipc")
        monkeypatch.setattr(codex_remote_tool.shutil, "which", lambda name: "C:/pnpm.cmd")
        monkeypatch.setattr(
            codex_remote_tool.requests,
            "get",
            MagicMock(
                side_effect=[
                    requests.RequestException("connection refused"),
                    _FakeResponse(status_code=200, json_data={"status": "ok"}),
                ]
            ),
        )
        spawn_mock = MagicMock(return_value=SimpleNamespace(id="proc_new"))
        monkeypatch.setattr(codex_remote_tool.process_registry, "spawn_local", spawn_mock)
        monkeypatch.setattr(
            codex_remote_tool.process_registry,
            "get",
            lambda session_id: _session(session_id, exited=False),
        )

        bridge = fresh_sidecar_manager.ensure_bridge_ready()

        assert bridge.autostarted is True
        assert bridge.process_session_id == "proc_new"
        spawn_mock.assert_called_once()
        args, kwargs = spawn_mock.call_args
        assert kwargs["cwd"] == str(farfield_repo)
        assert args[0] == codex_remote_tool.DEFAULT_START_COMMAND
        assert kwargs["env_vars"]["HOST"] == "127.0.0.1"
        assert kwargs["env_vars"]["PORT"] == "4311"
        assert (
            kwargs["env_vars"][
                f"{codex_remote_tool._HERMES_PROVIDER_ENV_FORCE_PREFIX}CODEX_CLI_PATH"
            ]
            == "C:/Codex/codex.exe"
        )
        assert (
            kwargs["env_vars"][
                f"{codex_remote_tool._HERMES_PROVIDER_ENV_FORCE_PREFIX}CODEX_IPC_SOCKET"
            ]
            == r"\\.\pipe\codex-ipc"
        )

    def test_missing_project_dir_returns_setup_error(
        self,
        monkeypatch,
        fresh_sidecar_manager,
    ):
        monkeypatch.setattr(codex_remote_tool, "load_config", lambda: _config(enabled=True, project_dir=""))
        monkeypatch.setattr(
            codex_remote_tool.requests,
            "get",
            MagicMock(side_effect=requests.RequestException("down")),
        )

        result = codex_remote_tool.codex_status()

        assert result["success"] is False
        assert "project_dir" in result["error"]
        assert result["details"]["expected_repo_marker"] == "apps/server/package.json"

    def test_exited_sidecar_restarts_on_next_call(
        self,
        monkeypatch,
        fresh_sidecar_manager,
        farfield_repo,
    ):
        monkeypatch.setattr(
            codex_remote_tool,
            "load_config",
            lambda: _config(enabled=True, project_dir=str(farfield_repo)),
        )
        monkeypatch.setattr(codex_remote_tool.shutil, "which", lambda name: "C:/pnpm.cmd")
        monkeypatch.setattr(
            codex_remote_tool.requests,
            "get",
            MagicMock(
                side_effect=[
                    requests.RequestException("down"),
                    _FakeResponse(status_code=200, json_data={"status": "ok"}),
                ]
            ),
        )
        fresh_sidecar_manager._managed_process_session_id = "proc_old"

        def fake_get(session_id):
            if session_id == "proc_old":
                return _session("proc_old", exited=True, exit_code=1, command="old")
            if session_id == "proc_new":
                return _session("proc_new", exited=False, command="new")
            return None

        spawn_mock = MagicMock(return_value=SimpleNamespace(id="proc_new"))
        monkeypatch.setattr(codex_remote_tool.process_registry, "spawn_local", spawn_mock)
        monkeypatch.setattr(codex_remote_tool.process_registry, "get", fake_get)

        bridge = fresh_sidecar_manager.ensure_bridge_ready()

        assert bridge.process_session_id == "proc_new"
        spawn_mock.assert_called_once()

    def test_farfield_cwd_is_used_when_project_dir_is_unset(
        self,
        monkeypatch,
        fresh_sidecar_manager,
        farfield_repo,
    ):
        monkeypatch.setattr(codex_remote_tool, "load_config", lambda: _config(enabled=False, project_dir=""))
        monkeypatch.setattr(codex_remote_tool.os, "getcwd", lambda: str(farfield_repo))
        monkeypatch.setattr(codex_remote_tool.shutil, "which", lambda name: "C:/pnpm.cmd")
        monkeypatch.setattr(
            codex_remote_tool.requests,
            "get",
            MagicMock(
                side_effect=[
                    requests.RequestException("down"),
                    _FakeResponse(status_code=200, json_data={"status": "ok"}),
                ]
            ),
        )
        spawn_mock = MagicMock(return_value=SimpleNamespace(id="proc_auto"))
        monkeypatch.setattr(codex_remote_tool.process_registry, "spawn_local", spawn_mock)
        monkeypatch.setattr(
            codex_remote_tool.process_registry,
            "get",
            lambda session_id: _session(session_id, exited=False),
        )

        bridge = fresh_sidecar_manager.ensure_bridge_ready()

        assert bridge.process_session_id == "proc_auto"
        args, kwargs = spawn_mock.call_args
        assert args[0] == codex_remote_tool.DEFAULT_START_COMMAND
        assert kwargs["cwd"] == str(farfield_repo)


class TestHttpMappings:
    @pytest.fixture(autouse=True)
    def _bridge_ready(self, monkeypatch, fresh_sidecar_manager):
        monkeypatch.setattr(codex_remote_tool, "load_config", lambda: _config(enabled=True))
        monkeypatch.setattr(
            codex_remote_tool._SIDECAR_MANAGER,
            "ensure_bridge_ready",
            lambda: codex_remote_tool.BridgeContext(
                base_url="http://127.0.0.1:4311",
                autostarted=False,
                process_session_id="proc_bridge",
            ),
        )

    def test_list_threads_maps_query_params(self, monkeypatch):
        captured = {}

        def fake_request(method, url, **kwargs):
            captured["method"] = method
            captured["url"] = url
            captured["kwargs"] = kwargs
            return _FakeResponse(status_code=200, json_data={"threads": []})

        monkeypatch.setattr(codex_remote_tool.requests, "request", fake_request)

        result = codex_remote_tool.codex_list_threads(
            limit=7,
            archived=True,
            all_pages=True,
            max_pages=3,
            cursor="cur_1",
        )

        assert result["success"] is True
        assert captured["method"] == "GET"
        assert captured["url"] == "http://127.0.0.1:4311/api/threads"
        assert captured["kwargs"]["params"] == {
            "limit": 7,
            "archived": "true",
            "all": "true",
            "maxPages": 3,
            "cursor": "cur_1",
        }

    def test_get_thread_state_fetches_live_state_and_stream_events(self, monkeypatch):
        calls = []

        def fake_request(method, url, **kwargs):
            calls.append((method, url, kwargs))
            if url.endswith("/live-state"):
                return _FakeResponse(status_code=200, json_data={"live": True})
            if url.endswith("/stream-events"):
                return _FakeResponse(status_code=200, json_data={"events": []})
            return _FakeResponse(status_code=200, json_data={"threadId": "thread/1"})

        monkeypatch.setattr(codex_remote_tool.requests, "request", fake_request)

        result = codex_remote_tool.codex_get_thread_state(
            thread_id="thread/1",
            include_stream_events=True,
            event_limit=9,
        )

        assert result["success"] is True
        assert [call[1] for call in calls] == [
            "http://127.0.0.1:4311/api/threads/thread%2F1",
            "http://127.0.0.1:4311/api/threads/thread%2F1/live-state",
            "http://127.0.0.1:4311/api/threads/thread%2F1/stream-events",
        ]
        assert calls[0][2]["params"] == {"includeTurns": "true"}
        assert calls[2][2]["params"] == {"limit": 9}

    def test_send_message_maps_camel_case_body(self, monkeypatch):
        captured = {}

        def fake_request(method, url, **kwargs):
            captured["method"] = method
            captured["url"] = url
            captured["kwargs"] = kwargs
            return _FakeResponse(status_code=200, json_data={"ok": True})

        monkeypatch.setattr(codex_remote_tool.requests, "request", fake_request)

        result = codex_remote_tool.codex_send_message(
            thread_id="thr_1",
            text="hello",
            owner_client_id="owner_1",
            cwd="D:/Hermes Agent",
            is_steering=True,
        )

        assert result["success"] is True
        assert captured["method"] == "POST"
        assert captured["url"] == "http://127.0.0.1:4311/api/threads/thr_1/messages"
        assert captured["kwargs"]["json"] == {
            "ownerClientId": "owner_1",
            "text": "hello",
            "cwd": "D:/Hermes Agent",
            "isSteering": True,
        }

    def test_409_error_is_preserved(self, monkeypatch):
        monkeypatch.setattr(
            codex_remote_tool.requests,
            "request",
            lambda *args, **kwargs: _FakeResponse(
                status_code=409,
                json_data={"error": "owner client required"},
            ),
        )

        result = codex_remote_tool.codex_interrupt(thread_id="thr_1")

        assert result["success"] is False
        assert result["http_status"] == 409
        assert result["error"] == "owner client required"
        assert result["details"]["body"] == {"error": "owner client required"}
