"""E4: SUMO start-up survives port clashes between parallel runs.

Two kinds of clash: our SUMO cannot bind the port (it exits), or we connect to
another run's SUMO on the same port. Both must end with a connection to our own
SUMO on a new port. The fake tests need no SUMO; the last test uses real SUMO.
"""
import os
import shutil
import subprocess
import time

import pytest
import traci
from traci import connection as _tc

import env.sumo_env as se


class _FakeProc:
    def __init__(self, dead):
        self._dead = dead

    def poll(self):
        return 1 if self._dead else None

    def kill(self):
        self._dead = True

    def wait(self):
        return 0


class _FakeConn:
    def __init__(self, prefix):
        self.closed = False

        class _Sim:
            def getOption(_self, name):
                assert name == "output-prefix"
                return prefix
        self.simulation = _Sim()

    def close(self, wait=True):
        self.closed = True


def _env():
    return se.SumoEnv.__new__(se.SumoEnv)


def _prefix(cmd):
    return cmd[cmd.index("--output-prefix") + 1]


def _patch(monkeypatch, ports, procs, behaviour):
    """behaviour[i]: 'dead' (SUMO exited), 'foreign' (other run's SUMO), 'ok'."""
    conns = []
    monkeypatch.setattr(se, "sumolib_free_port", lambda: next(ports))

    def fake_popen(cmd, *a, **k):
        p = _FakeProc(dead=behaviour[len(procs)] == "dead")
        procs.append((cmd, p))
        return p

    def fake_connect(port, **k):
        cmd, p = procs[-1]
        if p.poll() is not None:
            raise traci.TraCIException("TraCI server already finished")
        kind = behaviour[len(procs) - 1]
        c = _FakeConn("someone_else_" if kind == "foreign" else _prefix(cmd))
        conns.append(c)
        return c

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(traci, "connect", fake_connect)
    monkeypatch.setattr(traci, "switch", lambda label: None)
    return conns


def test_dead_sumo_is_retried_on_new_port(monkeypatch):
    procs = []
    _patch(monkeypatch, iter([5001, 5002]), procs, ["dead", "ok"])
    _env()._launch_sumo(["sumo", "-c", "x.sumocfg"])
    assert [c[c.index("--remote-port") + 1] for c, _ in procs] == ["5001", "5002"]
    assert all(c[:3] == ["sumo", "-c", "x.sumocfg"] for c, _ in procs)
    assert _prefix(procs[0][0]) != _prefix(procs[1][0])


def test_foreign_sumo_is_closed_and_retried(monkeypatch):
    procs = []
    conns = _patch(monkeypatch, iter([5001, 5002]), procs, ["foreign", "ok"])
    _env()._launch_sumo(["sumo"])
    assert conns[0].closed and not conns[1].closed
    assert procs[0][1].poll() is not None  # our first SUMO was stopped


def test_gives_up_after_attempts(monkeypatch):
    procs = []
    n = se.SumoEnv.SUMO_LAUNCH_ATTEMPTS
    _patch(monkeypatch, iter(range(6000, 6100)), procs, ["dead"] * n)
    with pytest.raises(traci.TraCIException):
        _env()._launch_sumo(["sumo"])
    assert len(procs) == n


def _sumo_bin():
    home = os.environ.get("SUMO_HOME")
    b = os.path.join(home, "bin", "sumo") if home else shutil.which("sumo")
    return b if b and os.path.exists(b) else None


@pytest.mark.skipif(_sumo_bin() is None, reason="SUMO not installed")
def test_real_foreign_sumo_on_same_port(monkeypatch):
    """Another run's SUMO already listens on the port we pick: we must end up on our own."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg2 = os.path.join(repo, "scenarios", "sumo_2", "t.sumocfg")
    cfg3 = os.path.join(repo, "scenarios", "sumo_3", "t.sumocfg")
    if not (os.path.isfile(cfg2) and os.path.isfile(cfg3)):
        pytest.skip("scenario files not generated")
    from sumolib.miscutils import getFreeSocketPort
    clash = getFreeSocketPort()
    other = subprocess.Popen([_sumo_bin(), "-c", cfg2, "--no-step-log", "true",
                              "--remote-port", str(clash)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)  # the other run's SUMO is listening on `clash`
    ports = iter([clash, getFreeSocketPort()])
    monkeypatch.setattr(se, "sumolib_free_port", lambda: next(ports))
    try:
        _env()._launch_sumo([_sumo_bin(), "-c", cfg3, "--no-step-log", "true"])
        assert "Motorcycle" in traci.vehicletype.getIDList()  # scenario 3 = our SUMO
        assert _tc.has("default")
    finally:
        try:
            traci.close()
        except Exception:
            pass
        if other.poll() is None:
            other.kill()
        other.wait()


def test_unexpected_error_is_retried(monkeypatch):
    """E4c: a foreign SUMO answering with an unknown status raises KeyError in traci."""
    procs = []
    conns = _patch(monkeypatch, iter([5001, 5002]), procs, ["ok", "ok"])

    class _Bad(_FakeConn):
        def __init__(self):
            super().__init__("x")

            class _Sim:
                def getOption(_self, name):
                    raise KeyError(50)
            self.simulation = _Sim()

    real = traci.connect
    calls = []

    def connect(port, **k):
        calls.append(port)
        return _Bad() if len(calls) == 1 else real(port, **k)

    monkeypatch.setattr(traci, "connect", connect)
    _env()._launch_sumo(["sumo"])
    assert calls == [5001, 5002]
