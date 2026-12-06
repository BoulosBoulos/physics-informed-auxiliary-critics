"""E4: a port clash at SUMO start-up is retried on a new port (no SUMO needed)."""
import subprocess

import pytest
import traci

import env.sumo_env as se


class _FakeProc:
    def __init__(self, dead):
        self._dead = dead
        self.killed = False

    def poll(self):
        return 1 if self._dead else None

    def kill(self):
        self.killed = True

    def wait(self):
        return 0


def _env():
    return se.SumoEnv.__new__(se.SumoEnv)


def test_port_clash_is_retried(monkeypatch):
    ports = iter([5001, 5002])
    procs = []
    connected = []

    def fake_popen(cmd, *a, **k):
        p = _FakeProc(dead=len(procs) == 0)  # first SUMO died: port in use
        procs.append((cmd, p))
        return p

    def fake_connect(port, **k):
        if k["proc"].poll() is not None:
            raise traci.TraCIException("TraCI server already finished")
        connected.append(port)

    monkeypatch.setattr(se, "sumolib_free_port", lambda: next(ports))
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(traci, "connect", fake_connect)
    monkeypatch.setattr(traci, "switch", lambda label: None)

    _env()._launch_sumo(["sumo", "-c", "x.sumocfg"])
    assert connected == [5002]
    assert [c[-1] for c, _ in procs] == ["5001", "5002"]
    assert procs[0][0][:3] == procs[1][0][:3] == ["sumo", "-c", "x.sumocfg"]


def test_gives_up_after_attempts(monkeypatch):
    ports = iter(range(6000, 6100))
    monkeypatch.setattr(se, "sumolib_free_port", lambda: next(ports))
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, *a, **k: _FakeProc(dead=True))

    def fake_connect(port, **k):
        raise traci.TraCIException("TraCI server already finished")

    monkeypatch.setattr(traci, "connect", fake_connect)
    with pytest.raises(traci.TraCIException):
        _env()._launch_sumo(["sumo"])
    assert next(ports) == 6000 + se.SumoEnv.SUMO_LAUNCH_ATTEMPTS
