"""Regression tests for `[mcp]` dual compatibility (mcp 1.x FastMCP & mcp 2.x MCPServer)."""

from __future__ import annotations

import builtins
import sys
import types

import pytest

from rfauto_contract import __version__
from rfauto_contract.integrations import mcp_server


class _DummyMCPServer:
    def __init__(self, name: str, *, version: str | None = None) -> None:
        self.name = name
        self.version = version
        self.tools: list[object] = []
        self.resources: list[tuple[str, object]] = []

    def tool(self):
        def _reg(fn):
            self.tools.append(fn)
            return fn

        return _reg

    def resource(self, uri: str):
        def _reg(fn):
            self.resources.append((uri, fn))
            return fn

        return _reg


class _DummyFastMCP:
    def __init__(self, name: str) -> None:
        self.name = name
        self._mcp_server = types.SimpleNamespace(version="0.0.0")
        self.tools: list[object] = []
        self.resources: list[tuple[str, object]] = []

    def tool(self):
        def _reg(fn):
            self.tools.append(fn)
            return fn

        return _reg

    def resource(self, uri: str):
        def _reg(fn):
            self.resources.append((uri, fn))
            return fn

        return _reg


def test_mcp_v2_server_compat_and_version(monkeypatch: pytest.MonkeyPatch) -> None:
    mcp_pkg = types.ModuleType("mcp")
    mcp_pkg.__version__ = "2.4.1"  # type: ignore[attr-defined]
    srv_pkg = types.ModuleType("mcp.server")
    v2_mod = types.ModuleType("mcp.server.mcpserver")
    v2_mod.MCPServer = _DummyMCPServer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp", mcp_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server", srv_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", v2_mod)
    monkeypatch.delitem(sys.modules, "mcp.server.fastmcp", raising=False)

    srv = mcp_server.create_mcp_server()
    assert isinstance(srv, _DummyMCPServer)
    assert srv.version == __version__
    assert len(srv.tools) == 25
    assert len(srv.resources) == 2


def test_mcp_v1_fastmcp_fallback_and_version(monkeypatch: pytest.MonkeyPatch) -> None:
    mcp_pkg = types.ModuleType("mcp")
    mcp_pkg.__version__ = "1.30.0"  # type: ignore[attr-defined]
    srv_pkg = types.ModuleType("mcp.server")
    v1_mod = types.ModuleType("mcp.server.fastmcp")
    v1_mod.FastMCP = _DummyFastMCP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp", mcp_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server", srv_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", v1_mod)
    monkeypatch.delitem(sys.modules, "mcp.server.mcpserver", raising=False)

    real_import = builtins.__import__

    def _block_v2(name, *args, **kwargs):
        if name == "mcp.server.mcpserver":
            raise ImportError("no v2 module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_v2)

    srv = mcp_server.create_mcp_server()
    assert isinstance(srv, _DummyFastMCP)
    assert srv._mcp_server.version == __version__
    assert len(srv.tools) == 25
    assert len(srv.resources) == 2


def test_mcp_incompatible_version_reports_real_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    mcp_pkg = types.ModuleType("mcp")
    mcp_pkg.__version__ = "9.0.0"  # type: ignore[attr-defined]
    srv_pkg = types.ModuleType("mcp.server")
    monkeypatch.setitem(sys.modules, "mcp", mcp_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server", srv_pkg)

    real_import = builtins.__import__

    def _block_both(name, *args, **kwargs):
        if name in ("mcp.server.mcpserver", "mcp.server.fastmcp"):
            raise ImportError(f"missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_both)

    with pytest.raises(ImportError, match="9\\.0\\.0"):
        mcp_server.create_mcp_server()
