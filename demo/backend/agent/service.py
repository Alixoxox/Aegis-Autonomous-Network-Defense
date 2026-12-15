"""AEGIS Windows background monitoring agent and Windows Service wrapper.

Supports:
- Running as a standalone background process (``python -m demo.backend.agent.service run``)
- Installing/starting/stopping/removing as a native Windows Service via ``pywin32``
- Enabling/disabling automatic startup on Windows login (HKCU Run key) or Service Auto-Start
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import psutil

try:
    import winreg
except ImportError:  # pragma: no cover
    winreg = None

try:
    import servicemanager
    import win32event
    import win32service
    import win32serviceutil
    HAS_PYWIN32 = True
except ImportError:  # pragma: no cover
    HAS_PYWIN32 = False

SERVICE_NAME = "AegisMonitoringAgent"
SERVICE_DISPLAY_NAME = "AEGIS Autonomous Network Defense Agent"
SERVICE_DESC = "Continuous host-based NIDS monitoring, flow extraction, and XGBoost/Hybrid inference agent."
RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
ROOT = Path(__file__).resolve().parents[3]


def get_process_metrics() -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    return {
        "pid": proc.pid,
        "cpu_percent": round(proc.cpu_percent(interval=None), 2),
        "memory_mb": round(mem.rss / (1024 * 1024), 2),
        "threads": proc.num_threads(),
        "uptime_seconds": round(time.time() - proc.create_time(), 1),
    }


def is_startup_enabled() -> bool:
    if winreg is None:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            winreg.QueryValueEx(key, SERVICE_NAME)
            return True
    except OSError:
        return False


def set_startup_enabled(enabled: bool) -> Dict[str, Any]:
    if winreg is None:
        return {"enabled": False, "error": "Windows registry not available"}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                pythonw = Path(sys.executable).with_name("pythonw.exe")
                exe = str(pythonw if pythonw.exists() else Path(sys.executable))
                cmd = f'"{exe}" -m demo.backend.agent.service run'
                winreg.SetValueEx(key, SERVICE_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, SERVICE_NAME)
                except FileNotFoundError:
                    pass
        return {"enabled": is_startup_enabled(), "method": "hkcu_run"}
    except OSError as exc:
        return {"enabled": is_startup_enabled(), "error": str(exc)}


def get_windows_service_status() -> Dict[str, Any]:
    if not HAS_PYWIN32:
        return {"installed": False, "state": "unavailable", "pywin32": False}
    try:
        status = win32serviceutil.QueryServiceStatus(SERVICE_NAME)
        state_code = status[1]
        state_map = {
            win32service.SERVICE_STOPPED: "stopped",
            win32service.SERVICE_START_PENDING: "starting",
            win32service.SERVICE_STOP_PENDING: "stopping",
            win32service.SERVICE_RUNNING: "running",
            win32service.SERVICE_PAUSED: "paused",
        }
        return {
            "installed": True,
            "state": state_map.get(state_code, f"unknown({state_code})"),
            "pywin32": True,
        }
    except Exception:
        return {"installed": False, "state": "not_installed", "pywin32": True}


def get_agent_status() -> Dict[str, Any]:
    return {
        "service_name": SERVICE_NAME,
        "process": get_process_metrics(),
        "startup_with_windows": is_startup_enabled(),
        "windows_service": get_windows_service_status(),
        "independent_of_browser": True,
    }


if HAS_PYWIN32:
    class AegisMonitoringService(win32serviceutil.ServiceFramework):
        _svc_name_ = SERVICE_NAME
        _svc_display_name_ = SERVICE_DISPLAY_NAME
        _svc_description_ = SERVICE_DESC

        def __init__(self, args):
            win32serviceutil.ServiceFramework.__init__(self, args)
            self.hWaitStop = win32event.CreateEvent(None, 0, 0, None)
            self._server = None

        def SvcStop(self):
            self.ReportServiceStatus(win32service.SERVICE_STOP_PENDING)
            if self._server is not None:
                self._server.should_exit = True
            win32event.SetEvent(self.hWaitStop)

        def SvcDoRun(self):
            servicemanager.LogMsg(
                servicemanager.EVENTLOG_INFORMATION_TYPE,
                servicemanager.PYS_SERVICE_STARTED,
                (self._svc_name_, ""),
            )
            import uvicorn
            from demo.backend.app import app

            config = uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="info")
            self._server = uvicorn.Server(config)
            self._server.run()


def run_standalone(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the AEGIS monitoring agent as a standalone local process."""
    import uvicorn
    from demo.backend.app import app

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run_standalone()
    elif HAS_PYWIN32:
        win32serviceutil.HandleCommandLine(AegisMonitoringService)
    else:
        run_standalone()
