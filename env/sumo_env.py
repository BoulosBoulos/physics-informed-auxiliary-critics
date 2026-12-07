"""SUMO T-intersection Gymnasium environment with TraCI.
Supports scenarios 1a-1d, 2, 3, 4. Full behavior diversity.
- Per-episode sampled maneuvers, styles, and timing via BehaviorSampler
- Random pothole placement
- Proper collision detection via SUMO events + proximity
- Intent features aligned with state-builder agent ordering
- GRU hidden state carryover support
- Real right-of-way negotiation via SUMO junction logic
- Dynamic visibility, path tracking, per-agent uncertainty
"""

from __future__ import annotations

import os
import math
import numpy as np
from typing import Any, Optional

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None

try:
    import traci
except ImportError:
    traci = None

try:
    import yaml
except ImportError:
    yaml = None

from state.builder import StateBuilder, _rot2d, _wrap, sumo_angle_to_psi
from state.ttc import ttc_np, T_CAP
from state.caps import tau_np

try:
    from sumolib.miscutils import getFreeSocketPort as sumolib_free_port
except Exception:  # pragma: no cover
    def sumolib_free_port():
        import socket
        with socket.socket() as s_:
            s_.bind(("", 0))
            return s_.getsockname()[1]
from env.contact import EGO_MARGIN, PED_RADIUS, vehicle_rect, rects_overlap, disc_touches_rect
from scenario.behavior_sampler import BehaviorSampler, BehaviorConfig, PED_SYNTHETIC_SIGMA

ACTION_NAMES = ["STOP", "CREEP", "YIELD", "GO", "ABORT"]
N_ACTIONS = 5

PI_ROW_AGENT, PI_ROW_EGO, PI_ROW_NONE = 0.8, 0.2, 0.5


def vehicle_priority_over_ego(ego_maneuver: str, agent_route: list, agent_edge: str) -> float:
    """pi_ROW for a vehicle (B5): does the agent have priority over the ego?

    Fixed per episode by the ego's maneuver and the agent's approach (the first
    edge of its route), not by the edges either is on at the moment. Returns
    PI_ROW_AGENT (0.8) if the agent has priority, PI_ROW_EGO (0.2) if the ego
    has, PI_ROW_NONE (0.5) if no rule decides or the agent has already left
    the junction (it is on an _out edge).

    Rules (right-hand traffic: left_in runs east, right_in west; the bar is the
    major road, the stem the minor road):
      - ego from the stem: every bar vehicle has priority over it;
      - ego on the bar: it has priority over stem vehicles (no non-ego
        vehicle starts on the stem in the current sampler; kept for
        completeness);
      - a left turn from the bar (right_in -> stem_out) yields to oncoming
        left_in traffic: if the ego makes it (right_stem), left_in vehicles
        have priority; if a vehicle makes it while the ego comes from
        left_in, the ego has priority.
    """
    if agent_edge.endswith("_out"):
        return PI_ROW_NONE
    approach = agent_route[0] if agent_route else agent_edge
    ego_start = EGO_MANEUVERS[ego_maneuver]["start_edge"]
    agent_on_bar = approach in ("left_in", "right_in")
    if ego_start == "stem_in":
        return PI_ROW_AGENT if agent_on_bar else PI_ROW_NONE
    if approach == "stem_in":
        return PI_ROW_EGO
    if ego_maneuver == "right_stem" and approach == "left_in":
        return PI_ROW_AGENT
    agent_turns_left = approach == "right_in" and bool(agent_route) and agent_route[-1] == "stem_out"
    if ego_start == "left_in" and agent_turns_left:
        return PI_ROW_EGO
    return PI_ROW_NONE


EGO_MANEUVERS = {
    "stem_right": {"route": "ego_stem_right", "start_edge": "stem_in", "exit_edge": "right_out"},
    "stem_left":  {"route": "ego_stem_left",  "start_edge": "stem_in", "exit_edge": "left_out"},
    "right_left": {"route": "ego_right_left", "start_edge": "right_in", "exit_edge": "left_out"},
    "right_stem": {"route": "ego_right_stem", "start_edge": "right_in", "exit_edge": "stem_out"},
    "left_right": {"route": "ego_left_right", "start_edge": "left_in", "exit_edge": "right_out"},
    "left_stem":  {"route": "ego_left_stem",  "start_edge": "left_in", "exit_edge": "stem_out"},
}

SCENARIOS_WITH_SIDEWALKS = frozenset({
    "1b", "2", "3", "4", "2_dense", "3_dense", "4_dense",
})
INNER_MARGIN_NO_SIDEWALK = 8.0
INNER_MARGIN_WITH_SIDEWALK = 11.0
OUTER_EXTENT = 30.0
FAR_EXTENT = 20.0

_DEFAULT_REWARD_CONFIG = {
    "w_prog": 1.0, "w_time": -0.1, "w_risk": -3.0, "w_coll": -20.0,
    "ttc_thr": 3.0, "d_coll": 2.0, "w_pothole": -5.0,
    "w_abort_comfort": -0.5,
    # Phase 31 Stage 1B fix: success bonus increased from +10 to +200 to provide
    # sufficient positive gradient against accumulated per-step costs in dense
    # traffic scenarios. See verification/phase31_investigation_2_dense.json
    # for diagnosis. Documented as a deliberate methodology design choice.
    "w_success": 200.0, "w_switch": -0.05, "w_rule": -2.0,
    # Phase 31 Stage 1D fix: potential-based reward shaping per Ng, Harada,
    # Russell (ICML 1999), finite-horizon form per Wiewiora (JAIR 2003).
    # F(s, a, s') = gamma_shaping * Phi(s') - Phi(s), Phi(s) = -d_route(s).
    # gamma_shaping = 1.0 makes the shaping telescope EXACTLY over any
    # episode regardless of whether s_T is terminal or truncated:
    #   sum_t F_t = -d_route(s_T) + d_route(s_0).
    # No drift bias, no reward-hacking exploit (Stage 1C with gamma=0.99
    # accumulated +209k mean_reward without any success because the
    # (1-gamma)*T*mean_d drift was farmable).
    # d_route is route distance along the assigned maneuver, computed
    # via SUMO's getDistanceRoad — must drive through the intersection.
    # w_shaping = success_bonus / typical_initial_route_distance ~ 200/70.
    "gamma_shaping": 1.0, "w_shaping": 3.0,
}


def _load_reward_config(path: str | None) -> dict:
    if path is None or yaml is None:
        return dict(_DEFAULT_REWARD_CONFIG)
    try:
        if not os.path.isabs(path):
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            path = os.path.join(base, path)
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        out = dict(_DEFAULT_REWARD_CONFIG)
        for k in out:
            if k in cfg:
                out[k] = float(cfg[k])
        return out
    except Exception:
        return dict(_DEFAULT_REWARD_CONFIG)


def _make_gym():
    return gym.Env if gym else object


def _clamp_depart_pos(dep_pos: float, edge_id: str, fallback_len: float) -> str:
    """Clamp departure position to actual SUMO edge length, return as string."""
    try:
        edge_len = traci.lane.getLength(f"{edge_id}_0")
    except Exception:
        edge_len = fallback_len
    clamped = float(np.clip(dep_pos, 0.0, max(0.0, edge_len - 1.0)))
    return f"{clamped:.1f}"


class SumoEnv(_make_gym()):
    """SUMO T-intersection: ego turns right. Full behavior diversity."""

    EGO_ID = "ego"
    OTHER_ID = "other"
    SCENARIO_TYPES = ["1a", "1b", "1c", "1d", "2", "3", "4",
                      "2_dense", "3_dense", "4_dense"]

    def __init__(
        self,
        scenario_dir: str | None = None,
        scenario_name: str = "1a",
        ego_maneuver: str = "stem_right",
        use_gui: bool = False,
        state_config: str | None = None,
        reward_config: str | None = "configs/reward/default.yaml",
        max_steps: int = 500,
        dt: float = 0.1,
        use_intent: bool = False,
        jm_ignore_fixed: float | None = None,
        buildings: bool = True,
        style_filter: str | None = None,
        state_ablation: str | None = None,
        seed: int | None = None,
    ):
        if gym:
            super().__init__()
        self.use_gui = use_gui
        self.max_steps = max_steps
        self.dt = dt
        self.use_intent = use_intent
        self.state_builder = StateBuilder(state_config)
        self.reward_cfg = _load_reward_config(reward_config)
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        from scenario.generator import SCENARIO_SPEC
        self.scenario_name = scenario_name if scenario_name in self.SCENARIO_TYPES else "1a"
        spec = SCENARIO_SPEC.get(self.scenario_name, (True, False, False, False))
        self._has_car, self._has_ped, self._has_moto, self._has_pothole = spec
        self._dense = "dense" in self.scenario_name
        base_scenario = self.scenario_name.replace("_dense", "")
        self.scenario_dir = scenario_dir or os.path.join(base, "scenarios", f"sumo_{base_scenario}")

        if ego_maneuver not in EGO_MANEUVERS:
            raise ValueError(f"Unknown ego_maneuver '{ego_maneuver}'. Must be one of: {list(EGO_MANEUVERS.keys())}")
        self.ego_maneuver = ego_maneuver
        self._ego_route_id = EGO_MANEUVERS[ego_maneuver]["route"]
        self._ego_start_edge = EGO_MANEUVERS[ego_maneuver]["start_edge"]
        self._ego_exit_edge = EGO_MANEUVERS[ego_maneuver]["exit_edge"]

        self._stem_len, self._bar_len = 60.0, 50.0
        self._load_dims()

        # Always include pothole slot (+1) so obs_dim is invariant across scenarios.
        # Sentinel=100.0 in non-pothole scenarios (matches PDE state convention).
        self._state_dim = 6 + 12 + 6 + 5 * 22 + 1  # = 135
        if use_intent:
            self._state_dim += 5 * 6  # = 165 with intent
        if spaces:
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self._state_dim,), dtype=np.float32)
        else:
            self.observation_space = type("ObsSpace", (), {"shape": (self._state_dim,)})()
        self.action_space = spaces.Discrete(N_ACTIONS) if spaces else type("ActSpace", (), {"n": N_ACTIONS})

        self._sumo_proc = None
        self._step_count = 0
        self._prev_ego = None
        self._jm_ignore_fixed = jm_ignore_fixed
        self._agent_history: dict[str, list] = {}
        self._agent_first_seen: dict[str, int] = {}
        self._gru_hidden = None
        self._behavior: Optional[BehaviorConfig] = None
        self._behavior_sampler = BehaviorSampler()
        self._buildings_enabled = buildings
        self._occlusion_templates = self._build_occlusion_templates()
        self._occlusion_polygons = []  # built in reset() after SUMO starts
        self._junction_offset = np.array([0.0, 0.0])  # set properly in _init_occlusion_geometry()
        self._style_filter = style_filter
        self._state_ablation = state_ablation
        self._pothole_box = np.array([[-4, 4], [-2, 2]])
        self._env_rng = np.random.default_rng()
        self._sumo_seed: int | None = None
        if seed is not None:
            self._seed_rngs(seed)
        self._collision_flag = False
        # B4: scripted pedestrian styles, state per pedestrian id
        self._ped_script_state: dict[str, dict] = {}
        self._crossing_shapes: list[np.ndarray] | None = None
        self._ped_style_assignments: dict[str, str] = {}
        self._cached_imperfection: dict[str, float] = {}

        # Phase 0F: ensemble of 3 bidirectional 3-layer LSTMs @ hidden=384.
        self._intent_predictor = None
        self._intent_ensemble: list = []
        if use_intent:
            from models.intent_style import IntentStylePredictor
            import torch
            self._intent_device = "cuda" if torch.cuda.is_available() else "cpu"
            for ens_idx in range(3):
                ckpt = os.path.join(base, "results",
                                    f"intent_model_v9_member{ens_idx}.pt")
                if not os.path.isfile(ckpt):
                    raise FileNotFoundError(
                        f"intent ensemble member missing: {ckpt}; cannot run "
                        f"with use_intent=True. Train v9 ensemble first "
                        f"(experiments/train_intent.py)."
                    )
                model = IntentStylePredictor(
                    input_dim=12, hidden_dim=384, num_layers=3,
                    bidirectional=True, dropout=0.2,
                ).eval().to(self._intent_device)
                data = torch.load(ckpt, map_location=self._intent_device)
                if "model" not in data:
                    raise ValueError(
                        f"Intent checkpoint at {ckpt} is missing the 'model' key."
                    )
                try:
                    model.load_state_dict(data["model"])
                except RuntimeError as e:
                    raise RuntimeError(
                        f"intent ensemble member {ens_idx} dimensionality mismatch "
                        f"({ckpt}): {e}"
                    ) from e
                self._intent_ensemble.append(model)
            # Backward-compat alias: any code reading _intent_predictor still
            # gets a working model (member 0) for shape checks.
            self._intent_predictor = self._intent_ensemble[0]

    def _load_dims(self):
        dims_path = os.path.join(self.scenario_dir, "scenario_dims.yaml")
        if os.path.isfile(dims_path) and yaml:
            try:
                with open(dims_path) as f:
                    d = yaml.safe_load(f) or {}
                self._stem_len = float(d.get("stem_length", self._stem_len))
                self._bar_len = float(d.get("bar_half_length", self._bar_len))
            except Exception:
                pass

    def _build_occlusion_templates(self):
        """Return occlusion polygon templates in the (0,0)-centered scenario frame.

        Four corner buildings (NW, NE, SW, SE) flanking the T-intersection.
        Inner margin is scenario-dependent: 8.0m for non-pedestrian scenarios,
        11.0m for pedestrian scenarios (clears road + sidewalk).
        """
        if not self._buildings_enabled:
            return []

        inner = (INNER_MARGIN_WITH_SIDEWALK
                 if self.scenario_name in SCENARIOS_WITH_SIDEWALKS
                 else INNER_MARGIN_NO_SIDEWALK)

        return [
            {"name": "building_NW", "corners": np.array([
                [-inner, inner], [-OUTER_EXTENT, inner], [-OUTER_EXTENT, FAR_EXTENT], [-inner, FAR_EXTENT],
            ])},
            {"name": "building_NE", "corners": np.array([
                [inner, inner], [OUTER_EXTENT, inner], [OUTER_EXTENT, FAR_EXTENT], [inner, FAR_EXTENT],
            ])},
            {"name": "building_SW", "corners": np.array([
                [-OUTER_EXTENT, -FAR_EXTENT], [-inner, -FAR_EXTENT], [-inner, -inner], [-OUTER_EXTENT, -inner],
            ])},
            {"name": "building_SE", "corners": np.array([
                [inner, -FAR_EXTENT], [OUTER_EXTENT, -FAR_EXTENT], [OUTER_EXTENT, -inner], [inner, -inner],
            ])},
        ]

    def _init_occlusion_geometry(self):
        """Build runtime occlusion polygons in SUMO frame.

        MUST be called AFTER _start_sumo(). Queries junction center from
        TraCI and offsets template corners accordingly.
        """
        if not self._occlusion_templates:
            self._occlusion_polygons = []
            # Still query junction offset for CZ sampling even without buildings
            try:
                jx, jy = traci.junction.getPosition("center")
                self._junction_offset = np.array([jx, jy], dtype=np.float64)
            except Exception:
                self._junction_offset = np.array([0.0, 0.0])
            return
        try:
            jx, jy = traci.junction.getPosition("center")
        except Exception:
            jx, jy = 0.0, 0.0
        self._junction_offset = np.array([jx, jy], dtype=np.float64)
        offset = self._junction_offset
        self._occlusion_polygons = [
            {
                "name": tpl["name"],
                "corners": tpl["corners"] + offset,
            }
            for tpl in self._occlusion_templates
        ]

    def _line_intersects_polygon(self, p1: np.ndarray, p2: np.ndarray, polygon: np.ndarray) -> bool:
        """Check if line segment p1-p2 intersects any edge of the polygon.

        Uses the standard 2D line segment intersection test.
        polygon: (N, 2) array of corner points.
        """
        n = len(polygon)
        for i in range(n):
            p3 = polygon[i]
            p4 = polygon[(i + 1) % n]
            d1 = p2 - p1
            d2 = p4 - p3
            cross = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(cross) < 1e-10:
                continue
            t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
            u = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / cross
            if 0 <= t <= 1 and 0 <= u <= 1:
                return True
        return False

    def _ray_polygon_edge_distance(
        self, origin: np.ndarray, direction: np.ndarray, p3: np.ndarray, p4: np.ndarray
    ) -> float | None:
        """Return distance along ray from origin in direction to edge p3-p4, or None."""
        d2 = p4 - p3
        cross = direction[0] * d2[1] - direction[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p3 - origin
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
        u = (diff[0] * direction[1] - diff[1] * direction[0]) / cross
        if t > 0 and 0 <= u <= 1:
            return float(t)
        return None

    def _scenario_has_static_ped(self, sumocfg: str) -> bool:
        try:
            ped_path = os.path.join(self.scenario_dir, "t_ped.rou.xml")
            if os.path.isfile(ped_path):
                return True
            with open(sumocfg, encoding="utf-8") as f:
                return "t_ped.rou.xml" in f.read()
        except Exception:
            return False

    def _start_sumo(self):
        if traci is None:
            raise RuntimeError("traci not installed. Install SUMO and set SUMO_HOME.")
        sumocfg = os.path.join(self.scenario_dir, "t.sumocfg")
        if not os.path.isfile(sumocfg) or (self._has_ped and self._scenario_has_static_ped(sumocfg)):
            from scenario.generator import ScenarioGenerator
            gen = ScenarioGenerator()
            gen.generate(self.scenario_dir, scenario_name=self.scenario_name)
        binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_home = os.environ.get("SUMO_HOME")
        if sumo_home:
            binary = os.path.join(sumo_home, "bin", binary)
        cmd = [
            binary, "-c", sumocfg,
            "--step-length", str(self.dt),
            "--no-step-log", "true",
            "--collision.action", "warn",
            "--collision.check-junctions", "true",
            "--intermodal-collision.action", "warn",
        ]
        if self._sumo_seed is not None:
            cmd.extend(["--seed", str(self._sumo_seed)])
        if self.use_gui:
            gui_settings = os.path.join(self.scenario_dir, "t_gui.xml")
            if os.path.isfile(gui_settings):
                cmd.extend(["--gui-settings-file", gui_settings])
        self._launch_sumo(cmd)

    SUMO_CONNECT_WAIT = 0.05   # s between connection attempts (traci.start: 1 s)
    SUMO_CONNECT_TIMEOUT = 60.0
    SUMO_LAUNCH_ATTEMPTS = 5   # E4: new port after a port clash

    def _launch_sumo(self, cmd: list) -> None:
        """Start SUMO and connect, polling every SUMO_CONNECT_WAIT seconds (E2-lite).

        Equivalent to traci.start(cmd): same command plus a free --remote-port,
        same default connection label, and traci.close() still ends the process.
        traci.start always waits 1 s between attempts, and SUMO is rarely
        listening at the first one, so every reset lost about 1 s.
        """
        import contextlib
        import io
        import subprocess

        from traci import connection as _tc
        if _tc.has("default"):  # same guard as traci.start
            raise traci.TraCIException("Connection 'default' is already active.")
        import uuid

        retries = int(self.SUMO_CONNECT_TIMEOUT / self.SUMO_CONNECT_WAIT)
        # E4: the free port is chosen before SUMO binds it, so with many runs in
        # parallel two of them can pick the same port. Then either SUMO exits with
        # "Address already in use", or (SUMO stops listening once its client is
        # connected) a run connects to another run's SUMO. Each launch therefore
        # passes a unique token as --output-prefix (no outputs are configured, so
        # it has no effect), reads it back after connecting, and on a failed start
        # or a foreign SUMO starts again on a new port.
        last_err = None
        for _ in range(self.SUMO_LAUNCH_ATTEMPTS):
            port = sumolib_free_port()
            token = f"run{os.getpid()}_{uuid.uuid4().hex[:12]}_"
            proc = subprocess.Popen(cmd + ["--remote-port", str(port), "--output-prefix", token])
            conn = None
            try:
                with contextlib.redirect_stdout(io.StringIO()):  # silence the retry messages
                    conn = traci.connect(port, numRetries=retries, proc=proc,
                                         waitBetweenRetries=self.SUMO_CONNECT_WAIT, label="default")
                if conn.simulation.getOption("output-prefix") == token:
                    traci.switch("default")
                    return
                last_err = traci.TraCIException("connected to another run's SUMO (port clash)")
            except Exception as e:  # E4c: a foreign SUMO can also answer with an unknown status (KeyError)
                last_err = e
            if conn is not None:  # a foreign SUMO: closing it makes its own run retry too
                try:
                    conn.close(wait=False)
                except Exception:
                    pass
                _tc._connections.pop("default", None)
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        raise last_err

    def _close_sumo(self):
        try:
            if traci:
                traci.close()
        except Exception:
            pass
        self._sumo_proc = None

    def _sample_behavior(self) -> BehaviorConfig:
        return self._behavior_sampler.sample(
            self._has_car, self._has_ped, self._has_moto, self._has_pothole,
            bar_len=self._bar_len,
            stem_len=self._stem_len,
            ego_maneuver=self.ego_maneuver,
            dense=self._dense,
            style_filter=self._style_filter,
            jm_ignore_fixed=self._jm_ignore_fixed,
        )

    # N1: right-of-way violations. SUMO 1.26 rejects junction-model parameters
    # set on a single vehicle, so each probability gets its own copy of the base
    # vehicle type. jmIgnoreFoeSpeed defaults to 0 (only standing foes can be
    # ignored); JM_IGNORE_FOE_SPEED lets a violator ignore a foe at any speed.
    JM_IGNORE_FOE_SPEED = 50.0

    @classmethod
    def _jm_type(cls, base_type: str, jm_ignore: float) -> str:
        """Vehicle type that ignores right of way with probability jm_ignore per step."""
        p = float(jm_ignore or 0.0)
        if p <= 0.0:
            return base_type
        type_id = f"{base_type}_jm{int(round(p * 1000)):04d}"
        if type_id not in traci.vehicletype.getIDList():
            traci.vehicletype.copy(base_type, type_id)
            traci.vehicletype.setParameter(type_id, "junctionModel.jmIgnoreFoeProb", f"{p:.4f}")
            traci.vehicletype.setParameter(type_id, "junctionModel.jmIgnoreFoeSpeed",
                                           f"{cls.JM_IGNORE_FOE_SPEED:.1f}")
        return type_id

    def _ensure_route(self, route_id: str, edges_str: str) -> str:
        try:
            existing = traci.route.getIDList()
            if route_id in existing:
                return route_id
            traci.route.add(route_id, edges_str.split())
            return route_id
        except Exception:
            return route_id

    def _spawn_actors(self, bcfg: BehaviorConfig):
        """Spawn actors with sampled behavior using TraCI."""
        traci.vehicle.add(self.EGO_ID, self._ego_route_id, depart="0", typeID="Car")

        if bcfg.car and self._has_car:
            cb = bcfg.car
            route_id = self._ensure_route(f"car_{cb.maneuver}", cb.route_edges)
            type_id = self._jm_type("CarOther", cb.jm_ignore)  # N1
            first_edge = cb.route_edges.split()[0]
            dep_pos_str = _clamp_depart_pos(
                cb.depart_pos if cb.depart_pos is not None else 0.0,
                first_edge, self._bar_len - 2.0,
            )
            traci.vehicle.add(self.OTHER_ID, route_id, depart=str(cb.depart_time),
                              typeID=type_id, departPos=dep_pos_str)
            try:
                traci.vehicle.setMaxSpeed(self.OTHER_ID, cb.max_speed)
                traci.vehicle.setAccel(self.OTHER_ID, cb.accel)
                traci.vehicle.setDecel(self.OTHER_ID, cb.decel)
                traci.vehicle.setTau(self.OTHER_ID, cb.tau)
                traci.vehicle.setImperfection(self.OTHER_ID, cb.sigma)
                traci.vehicle.setSpeedFactor(self.OTHER_ID, cb.speed_factor)
            except Exception:
                pass

        if bcfg.motorcycle and self._has_moto:
            mb = bcfg.motorcycle
            route_id = self._ensure_route(f"moto_{mb.maneuver}", mb.route_edges)
            type_id = self._jm_type("Motorcycle", mb.jm_ignore)  # N1
            first_edge = mb.route_edges.split()[0]
            dep_pos_str = _clamp_depart_pos(
                mb.depart_pos if mb.depart_pos is not None else 0.0,
                first_edge, self._bar_len - 2.0,
            )
            traci.vehicle.add("motorcyclist", route_id, depart=str(mb.depart_time),
                              typeID=type_id, departPos=dep_pos_str)
            try:
                traci.vehicle.setMaxSpeed("motorcyclist", mb.max_speed)
                traci.vehicle.setAccel("motorcyclist", mb.accel)
                traci.vehicle.setDecel("motorcyclist", mb.decel)
                traci.vehicle.setTau("motorcyclist", mb.tau)
                traci.vehicle.setImperfection("motorcyclist", mb.sigma)
            except Exception:
                pass

        if bcfg.pedestrian and self._has_ped:
            pb = bcfg.pedestrian
            try:
                if "ped0" in traci.person.getIDList():
                    traci.person.remove("ped0")
            except Exception:
                pass
            try:
                edges = pb.route_edges.split()
                from_edge = edges[0] if edges else "left_in"
                to_edge = edges[-1] if len(edges) > 1 else "right_out"
                dep_pos = pb.depart_pos if pb.depart_pos is not None else 0.0
                try:
                    edge_len = traci.lane.getLength(f"{from_edge}_0")
                    if pb.depart_dist is not None:  # B13: real edge length, either direction
                        dep_pos = edge_len - pb.depart_dist if from_edge.endswith("_in") else pb.depart_dist
                    dep_pos = float(np.clip(dep_pos, 0.0, max(0.0, edge_len - 1.0)))
                except Exception:
                    dep_pos = float(np.clip(dep_pos, 0.0, max(0.0, self._bar_len - 2.0)))
                traci.person.add("ped0", from_edge, pos=dep_pos, depart=pb.depart_time)
                traci.person.appendWalkingStage("ped0", [from_edge, to_edge], arrivalPos=-1)
                traci.person.setSpeed("ped0", pb.ped_speed)
                # B13: walk at the style's speed; no extra SUMO speed factor (default ~N(1, 0.1))
                traci.person.setSpeedFactor("ped0", 1.0)
            except Exception:
                try:
                    traci.person.add("ped0", "left_in", pos=0.0, depart=pb.depart_time)
                    traci.person.appendWalkingStage("ped0", ["left_in", "right_out"], arrivalPos=-1)
                    traci.person.setSpeed("ped0", pb.ped_speed)
                    # B13: walk at the style's speed; no extra SUMO speed factor (default ~N(1, 0.1))
                    traci.person.setSpeedFactor("ped0", 1.0)
                except Exception:
                    pass
            self._ped_style_assignments["ped0"] = pb.style

        # Insurance car (always spawned when available)
        if bcfg.car2 and self._has_car:
            cb2 = bcfg.car2
            route_id = self._ensure_route(f"car2_{cb2.maneuver}", cb2.route_edges)
            first_edge = cb2.route_edges.split()[0]
            dep_pos_str = _clamp_depart_pos(
                cb2.depart_pos if cb2.depart_pos is not None else 0.0,
                first_edge, self._bar_len - 2.0,
            )
            traci.vehicle.add("other2", route_id, depart=str(cb2.depart_time),
                              typeID=self._jm_type("CarOther", cb2.jm_ignore), departPos=dep_pos_str)
            try:
                traci.vehicle.setMaxSpeed("other2", cb2.max_speed)
                traci.vehicle.setAccel("other2", cb2.accel)
                traci.vehicle.setDecel("other2", cb2.decel)
                traci.vehicle.setTau("other2", cb2.tau)
                traci.vehicle.setImperfection("other2", cb2.sigma)
            except Exception:
                pass

        # Insurance pedestrian (always spawned when available)
        if bcfg.pedestrian2 and self._has_ped:
            pb2 = bcfg.pedestrian2
            try:
                edges2 = pb2.route_edges.split()
                from_edge2 = edges2[0] if edges2 else "right_out"
                to_edge2 = edges2[-1] if len(edges2) > 1 else "left_in"
                dep_pos2 = pb2.depart_pos if pb2.depart_pos is not None else 0.0
                try:
                    edge_len = traci.lane.getLength(f"{from_edge2}_0")
                    if pb2.depart_dist is not None:  # B13: real edge length, either direction
                        dep_pos2 = edge_len - pb2.depart_dist if from_edge2.endswith("_in") else pb2.depart_dist
                    dep_pos2 = float(np.clip(dep_pos2, 0.0, max(0.0, edge_len - 1.0)))
                except Exception:
                    dep_pos2 = float(np.clip(dep_pos2, 0.0, max(0.0, self._bar_len - 2.0)))
                traci.person.add("ped1", from_edge2, pos=dep_pos2, depart=pb2.depart_time)
                traci.person.appendWalkingStage("ped1", [from_edge2, to_edge2], arrivalPos=-1)
                traci.person.setSpeed("ped1", pb2.ped_speed)
                # B13: walk at the style's speed; no extra SUMO speed factor (default ~N(1, 0.1))
                traci.person.setSpeedFactor("ped1", 1.0)
            except Exception:
                pass
            self._ped_style_assignments["ped1"] = pb2.style

        # Third car (dense only)
        if getattr(bcfg, 'car3', None) and self._has_car:
            cb3 = bcfg.car3
            route_id = self._ensure_route(f"car3_{cb3.maneuver}", cb3.route_edges)
            first_edge = cb3.route_edges.split()[0]
            dep_pos_str = _clamp_depart_pos(
                cb3.depart_pos if cb3.depart_pos is not None else 0.0,
                first_edge, self._bar_len - 2.0,
            )
            traci.vehicle.add("other3", route_id, depart=str(cb3.depart_time),
                              typeID=self._jm_type("CarOther", cb3.jm_ignore), departPos=dep_pos_str)
            try:
                traci.vehicle.setMaxSpeed("other3", cb3.max_speed)
                traci.vehicle.setAccel("other3", cb3.accel)
                traci.vehicle.setDecel("other3", cb3.decel)
                traci.vehicle.setTau("other3", cb3.tau)
                traci.vehicle.setImperfection("other3", cb3.sigma)
            except Exception:
                pass

        # Third pedestrian (dense only)
        if getattr(bcfg, 'pedestrian3', None) and self._has_ped:
            pb3 = bcfg.pedestrian3
            try:
                edges3 = pb3.route_edges.split()
                from_edge3 = edges3[0] if edges3 else "left_in"
                to_edge3 = edges3[-1] if len(edges3) > 1 else "right_out"
                dep_pos3 = pb3.depart_pos if pb3.depart_pos is not None else 0.0
                try:
                    edge_len = traci.lane.getLength(f"{from_edge3}_0")
                    if pb3.depart_dist is not None:  # B13: real edge length, either direction
                        dep_pos3 = edge_len - pb3.depart_dist if from_edge3.endswith("_in") else pb3.depart_dist
                    dep_pos3 = float(np.clip(dep_pos3, 0.0, max(0.0, edge_len - 1.0)))
                except Exception:
                    dep_pos3 = float(np.clip(dep_pos3, 0.0, max(0.0, self._bar_len - 2.0)))
                traci.person.add("ped2", from_edge3, pos=dep_pos3, depart=pb3.depart_time)
                traci.person.appendWalkingStage("ped2", [from_edge3, to_edge3], arrivalPos=-1)
                traci.person.setSpeed("ped2", pb3.ped_speed)
                # B13: walk at the style's speed; no extra SUMO speed factor (default ~N(1, 0.1))
                traci.person.setSpeedFactor("ped2", 1.0)
            except Exception:
                pass
            self._ped_style_assignments["ped2"] = pb3.style

        # Insurance motorcycle
        if getattr(bcfg, 'motorcycle2', None) and self._has_moto:
            mb2 = bcfg.motorcycle2
            route_id = self._ensure_route(f"moto2_{mb2.maneuver}", mb2.route_edges)
            first_edge = mb2.route_edges.split()[0]
            dep_pos_str = _clamp_depart_pos(
                mb2.depart_pos if mb2.depart_pos is not None else 0.0,
                first_edge, self._bar_len - 2.0,
            )
            traci.vehicle.add("motorcyclist2", route_id, depart=str(mb2.depart_time),
                              typeID=self._jm_type("Motorcycle", mb2.jm_ignore), departPos=dep_pos_str)
            try:
                traci.vehicle.setMaxSpeed("motorcyclist2", mb2.max_speed)
                traci.vehicle.setAccel("motorcyclist2", mb2.accel)
                traci.vehicle.setDecel("motorcyclist2", mb2.decel)
                traci.vehicle.setTau("motorcyclist2", mb2.tau)
                traci.vehicle.setImperfection("motorcyclist2", mb2.sigma)
            except Exception:
                pass

        if bcfg.pothole and self._has_pothole:
            ph = bcfg.pothole
            self._pothole_box = np.array([
                [ph.x - ph.half_w, ph.x + ph.half_w],
                [ph.y - ph.half_h, ph.y + ph.half_h],
            ])

    def _check_collision_sumo(self) -> tuple[bool, str | None]:
        """Collisions SUMO reports for the ego (B2): (collided, other participant id).

        getCollisions also covers vehicle-person collisions, which
        getCollidingVehiclesIDList does not.
        """
        try:
            for c in traci.simulation.getCollisions():
                if c.collider == self.EGO_ID:
                    return True, c.victim
                if c.victim == self.EGO_ID:
                    return True, c.collider
            if self.EGO_ID in traci.simulation.getCollidingVehiclesIDList():
                return True, None
        except Exception:
            pass
        return False, None

    def _vehicle_dims(self, vid: str) -> tuple[float, float]:
        if vid not in self._veh_dims:
            self._veh_dims[vid] = (float(traci.vehicle.getLength(vid)), float(traci.vehicle.getWidth(vid)))
        return self._veh_dims[vid]

    def _check_contact(self, ego: dict, agents: list) -> str | None:
        """Id of an agent in body contact with the ego (B2), else None.

        Ego body: its length x width rectangle behind the front bumper,
        enlarged by EGO_MARGIN. Vehicles: their own rectangle. Pedestrians: a
        PED_RADIUS disc at their position.
        """
        L, W = self._vehicle_dims(self.EGO_ID)
        ego_rect = vehicle_rect(ego["p"], float(ego["psi"]), L, W, margin=EGO_MARGIN)
        for ag in agents:
            if ag.get("type") == "ped":
                if disc_touches_rect(ag["p"], PED_RADIUS, ego_rect):
                    return ag["id"]
            else:
                l_i, w_i = self._vehicle_dims(ag["id"])
                if rects_overlap(ego_rect, vehicle_rect(ag["p"], float(ag["psi"]), l_i, w_i)):
                    return ag["id"]
        return None

    def _in_pothole(self, p: np.ndarray) -> bool:
        return bool(
            self._pothole_box[0, 0] <= p[0] <= self._pothole_box[0, 1]
            and self._pothole_box[1, 0] <= p[1] <= self._pothole_box[1, 1]
        )

    def _dist_to_pothole(self, p: np.ndarray) -> float:
        cx = (self._pothole_box[0, 0] + self._pothole_box[0, 1]) / 2
        cy = (self._pothole_box[1, 0] + self._pothole_box[1, 1]) / 2
        return float(np.linalg.norm(p - np.array([cx, cy])))

    def _randomize_pothole(self):
        """Randomize pothole size and position each episode."""
        length = self._env_rng.uniform(4.0, 12.0)
        width = self._env_rng.uniform(2.0, 4.0)
        half_l = length / 2
        half_w = width / 2

        if self._ego_start_edge == "stem_in":
            pot_x = self._env_rng.uniform(-2.0, 2.0)
            pot_y = self._env_rng.uniform(-40.0, -5.0)
        elif "right" in self._ego_start_edge:
            pot_x = self._env_rng.uniform(10.0, 40.0)
            pot_y = self._env_rng.uniform(-2.0, 2.0)
        else:
            pot_x = self._env_rng.uniform(-40.0, -10.0)
            pot_y = self._env_rng.uniform(-2.0, 2.0)

        self._pothole_box = np.array([
            [pot_x - half_l, pot_x + half_l],
            [pot_y - half_w, pot_y + half_w],
        ])

        try:
            traci.polygon.remove("pothole")
        except Exception:
            pass
        try:
            shape = [
                (pot_x - half_l, pot_y - half_w),
                (pot_x + half_l, pot_y - half_w),
                (pot_x + half_l, pot_y + half_w),
                (pot_x - half_l, pot_y + half_w),
            ]
            traci.polygon.add("pothole", shape, color=(51, 38, 25, 200),
                              fill=True, layer=1, polygonType="pothole")
        except Exception:
            pass

    def _seed_rngs(self, seed: int) -> None:
        """Seed the environment's and the behavior sampler's RNGs (B10)."""
        self._env_rng = np.random.default_rng(seed)
        self._behavior_sampler.rng = np.random.RandomState(seed)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._seed_rngs(seed)
        # B10: per-episode SUMO seed, drawn from the (seeded) environment RNG, so
        # SUMO's driver-imperfection noise varies between episodes but is
        # reproducible from the run seed.
        self._sumo_seed = int(self._env_rng.integers(0, 2**31 - 1))
        self._close_sumo()
        self._start_sumo()
        self._init_occlusion_geometry()
        if not self._buildings_enabled:
            for bname in ("building_NW", "building_NE", "building_SW", "building_SE"):
                try:
                    traci.polygon.remove(bname)
                except Exception:
                    pass
        self._load_dims()
        self._step_count = 0
        self._agent_history = {}
        self._agent_first_seen = {}
        self._gru_hidden = None
        self._collision_flag = False
        self._near_miss_count = 0
        self._veh_dims = {}
        self._ped_script_state.clear()
        self._crossing_shapes = None  # re-read from SUMO after each restart
        self._ped_style_assignments.clear()
        self._cached_imperfection.clear()
        self._prev_action = None
        self._prev_psi = None

        self._behavior = self._sample_behavior()
        self._spawn_actors(self._behavior)

        if self._has_pothole:
            self._randomize_pothole()

        for _ in range(30):
            traci.simulationStep()
            if self.EGO_ID in traci.vehicle.getIDList():
                break

        # B11: an episode without the ego is meaningless; fail loudly.
        if self.EGO_ID not in traci.vehicle.getIDList():
            raise RuntimeError(
                f"ego was not inserted within 30 steps ({self.scenario_name}/{self.ego_maneuver})")
        self._ego_arrived = False
        try:
            traci.vehicle.setSpeedMode(self.EGO_ID, 0)
        except Exception:
            pass

        # Phase 31 Stage 1D fix: route-distance shaping (Wiewiora 2003).
        # Phi(s) = -d_route(s) where d_route is the SUMO driving-distance
        # along the assigned maneuver route to the exit-edge endpoint.
        # gamma_shaping = 1 makes the per-episode shaping telescope EXACTLY:
        #   sum_t F_t = -d_route(s_T) + d_route(s_0)
        # regardless of terminal/truncation, eliminating the (1-gamma)
        # drift bias that Stage 1C with gamma=0.99 allowed the agent to farm.
        try:
            exit_lane_shape = traci.lane.getShape(f"{self._ego_exit_edge}_0")
            self._ego_exit_xy = np.array(exit_lane_shape[-1], dtype=float)
        except Exception:
            # Fallback: derive from network geometry (after netconvert offset).
            if self._ego_exit_edge == "right_out":
                self._ego_exit_xy = np.array([self._bar_len, 0.0])
            elif self._ego_exit_edge == "left_out":
                self._ego_exit_xy = np.array([-self._bar_len, 0.0])
            else:  # stem_out
                self._ego_exit_xy = np.array([0.0, -self._stem_len])
        self._init_route_geometry()
        self._distance_to_exit_prev = self._compute_d_route_to_exit()
        self._d_exit_initial = self._distance_to_exit_prev
        self._cum_shaping_episode = 0.0

        ego = self._get_ego()
        self._prev_psi = ego["psi"]
        self._prev_ego = {"a": 0.0, "psi_dot": 0.0}
        raw = self._get_raw_obs()
        built = self.state_builder.build(raw, self._prev_ego)
        state = self._augment_state(built, raw)
        self._update_agent_history(raw, built)
        self._prev_ego = {"a": ego.get("a", 0), "psi_dot": ego.get("psi_dot", 0.0)}
        ttc_min = self._compute_ttc_min()
        info = {
            "raw_obs": raw, "built": built,
            "ttc_min": ttc_min,
            "collision": False,
            "behavior": self._behavior,
            "sumo_seed": self._sumo_seed,
        }
        return state.astype(np.float32), info

    def _init_route_geometry(self) -> None:
        """Record the ego's route geometry once per episode (B7).

        Distances along the route are then measured with SUMO's odometer
        (traci.vehicle.getDistance), so they are exact on internal junction
        lanes too and never increase while the ego drives forward:
          - _route_to_stop: from the reset position to the end of the start
            edge (the stop line, where the junction begins);
          - _route_to_exit: from the reset position to the end of the exit
            edge, i.e. the end of the route.
        """
        self._odo0 = 0.0
        self._route_to_stop = 0.0
        self._route_to_exit = 0.0
        if self.EGO_ID not in traci.vehicle.getIDList():
            return
        self._odo0 = float(traci.vehicle.getDistance(self.EGO_ID))
        edge = traci.vehicle.getRoadID(self.EGO_ID)
        pos = float(traci.vehicle.getLanePosition(self.EGO_ID))
        start_len = float(traci.lane.getLength(traci.vehicle.getLaneID(self.EGO_ID)))
        self._route_to_stop = max(0.0, start_len - pos)
        exit_len = float(traci.lane.getLength(f"{self._ego_exit_edge}_0"))
        d = traci.simulation.getDistanceRoad(edge, pos, self._ego_exit_edge, exit_len, isDriving=True)
        if d is None or not (0.0 <= d < 1e6):
            raise RuntimeError(f"no driving route from {edge} to {self._ego_exit_edge}")
        self._route_to_exit = float(d)

    def _route_travelled(self) -> float:
        """Distance driven along the route since reset (odometer)."""
        return max(0.0, float(traci.vehicle.getDistance(self.EGO_ID)) - self._odo0)

    def _compute_d_route_to_exit(self) -> float:
        """Route distance from the ego to the end of its route (B7).

        Used for d_exit and for the potential-based shaping Phi(s) = -d_route.
        Monotone along the route (v1 jumped to the full exit-edge length on
        internal junction lanes). Returns 0.0 when the ego has left the
        simulation.
        """
        if self.EGO_ID not in traci.vehicle.getIDList():
            return 0.0
        return max(0.0, self._route_to_exit - self._route_travelled())

    def _get_ego(self) -> dict:
        if self.EGO_ID not in traci.vehicle.getIDList():
            return {"p": np.array([0.0, 0.0]), "psi": 0.0, "v": 0.0, "a": 0.0, "psi_dot": 0.0}
        pos = traci.vehicle.getPosition(self.EGO_ID)
        angle = traci.vehicle.getAngle(self.EGO_ID)
        speed = traci.vehicle.getSpeed(self.EGO_ID)
        accel = traci.vehicle.getAcceleration(self.EGO_ID)
        psi = sumo_angle_to_psi(angle)
        psi_dot = 0.0
        if self._prev_psi is not None and self.dt > 0:
            dpsi = np.arctan2(np.sin(psi - self._prev_psi), np.cos(psi - self._prev_psi))
            psi_dot = dpsi / self.dt
        return {"p": np.array(pos, dtype=float), "psi": psi, "v": speed, "a": accel, "psi_dot": psi_dot}

    def _get_agent_lane_dist(self, vid: str) -> tuple[float, float]:
        """Compute route-based distances to junction for a vehicle agent."""
        try:
            edge = traci.vehicle.getRoadID(vid)
            lane_pos = traci.vehicle.getLanePosition(vid)
            lane_len = traci.lane.getLength(traci.vehicle.getLaneID(vid))
            remaining = max(0.0, lane_len - lane_pos)
            if "out" in edge:
                return 0.0, remaining
            if edge.startswith(":"):  # B8: inside the junction, i.e. in the conflict zone
                return 0.0, remaining
            return remaining, remaining + 10.0
        except Exception:
            return 0.0, 0.0

    def _get_agents(self) -> list[dict]:
        agents = []
        ego_pos = np.array([0.0, 0.0])
        if self.EGO_ID in traci.vehicle.getIDList():
            ego_pos = np.array(traci.vehicle.getPosition(self.EGO_ID), dtype=float)

        for vid in traci.vehicle.getIDList():
            if vid == self.EGO_ID:
                continue
            pos = traci.vehicle.getPosition(vid)
            angle = traci.vehicle.getAngle(vid)
            speed = traci.vehicle.getSpeed(vid)
            accel = traci.vehicle.getAcceleration(vid)
            if "motorcyclist" in vid:
                atype = "cyc"
            else:
                atype = "veh"

            d_cz_i, d_exit_i = self._get_agent_lane_dist(vid)
            dist = np.linalg.norm(np.array(pos, dtype=float) - ego_pos) + 1e-6
            sigma_i = float(np.clip(dist / 50.0, 0.05, 1.0))

            try:
                agent_route = traci.vehicle.getRoute(vid)
                has_in = any("_in" in e for e in agent_route)
                has_out = any("_out" in e for e in agent_route)
                chi_i = 1.0 if (has_in and has_out) else 0.0
            except Exception:
                chi_i = 0.5

            try:  # B5: 0.8 = the agent has priority over the ego
                pi_row_i = vehicle_priority_over_ego(
                    self.ego_maneuver, list(traci.vehicle.getRoute(vid)), traci.vehicle.getRoadID(vid))
            except Exception:
                pi_row_i = PI_ROW_NONE

            nu_i = self._compute_los(ego_pos, np.array(pos, dtype=float), vid)

            # State ablation: override per-agent visibility
            if self._state_ablation == "no_visibility":
                nu_i = 1.0
                sigma_i = 0.0

            if vid not in self._cached_imperfection:
                try:
                    self._cached_imperfection[vid] = float(traci.vehicle.getImperfection(vid))
                except Exception:
                    self._cached_imperfection[vid] = 0.15
            sigma_driver_i = self._cached_imperfection[vid]

            agents.append({
                "id": vid, "p": np.array(pos, dtype=float),
                "psi": sumo_angle_to_psi(angle), "v": speed, "a": accel,
                "type": atype, "nu": nu_i, "sigma": sigma_i,
                "sigma_driver": sigma_driver_i,
                "d_cz": d_cz_i, "d_exit": d_exit_i,
                "chi": chi_i, "pi_row": pi_row_i,
                # B8: past the junction (on an _out edge); ranked last
                "exited": traci.vehicle.getRoadID(vid).endswith("_out"),
            })

        for pid in traci.person.getIDList():
            pos = traci.person.getPosition(pid)
            speed = traci.person.getSpeed(pid)
            try:
                ped_angle = traci.person.getAngle(pid)
                ped_psi = sumo_angle_to_psi(ped_angle)
            except Exception:
                ped_psi = 0.0

            ped_pos = np.array(pos, dtype=float)
            dist = np.linalg.norm(ped_pos - ego_pos) + 1e-6
            # B4: SUMO's own geometry. On a crossing lane (:center_c*) the
            # pedestrian is in the crosswalk: d_cz = 0, absolute priority.
            # Otherwise d_cz = distance to the nearest crossing.
            try:
                ped_road = traci.person.getRoadID(pid)
            except Exception:
                ped_road = ""
            in_crosswalk = ped_road.startswith(":center_c")
            ped_d_cz = 0.0 if in_crosswalk else self._dist_to_nearest_crossing(ped_pos)
            sigma_i = float(np.clip(dist / 50.0, 0.05, 1.0))
            nu_i = self._compute_los(ego_pos, ped_pos, pid)
            pi_row_ped = 1.0 if in_crosswalk else 0.5

            # State ablation: override per-agent visibility
            if self._state_ablation == "no_visibility":
                nu_i = 1.0
                sigma_i = 0.0

            if pid not in self._cached_imperfection:
                style = self._ped_style_assignments.get(pid, "normal_walk")
                self._cached_imperfection[pid] = PED_SYNTHETIC_SIGMA.get(style, 0.15)
            sigma_driver_i = self._cached_imperfection[pid]

            agents.append({
                "id": pid, "p": ped_pos,
                "psi": ped_psi, "v": speed, "a": 0.0,
                "type": "ped", "nu": nu_i, "sigma": sigma_i,
                "sigma_driver": sigma_driver_i,
                "d_cz": ped_d_cz, "d_exit": max(0, ped_d_cz - 5),
                "chi": 1.0, "pi_row": pi_row_ped,
                "exited": False,
            })
        return agents

    def _get_crossing_shapes(self) -> list[np.ndarray]:
        """Centre-line polylines of the junction's pedestrian crossings (B4)."""
        if self._crossing_shapes is None:
            shapes = []
            try:
                for lid in traci.lane.getIDList():
                    if lid.startswith(":center_c"):
                        shapes.append(np.asarray(traci.lane.getShape(lid), dtype=float))
            except Exception:
                pass
            self._crossing_shapes = shapes
        return self._crossing_shapes

    def _dist_to_nearest_crossing(self, p: np.ndarray) -> float:
        """Distance from p to the nearest crossing centre line (B4).

        Falls back to the distance to the junction centre when the network has
        no crossings.
        """
        shapes = self._get_crossing_shapes()
        p = np.asarray(p, dtype=float)
        if not shapes:
            return float(np.linalg.norm(p - self._junction_offset))
        best = np.inf
        for shape in shapes:
            for a, b in zip(shape[:-1], shape[1:]):
                ab = b - a
                t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
                best = min(best, float(np.linalg.norm(p - (a + t * ab))))
        return best

    def _compute_los(self, ego_pos: np.ndarray, agent_pos: np.ndarray, agent_id: str) -> float:
        """Compute line-of-sight visibility. Returns 1.0 if clear, decays if occluded."""
        # Check static occlusion (buildings) first
        for occ in self._occlusion_polygons:
            if self._line_intersects_polygon(ego_pos, agent_pos, occ["corners"]):
                return 0.05  # almost fully occluded by building

        all_positions = []
        try:
            for vid in traci.vehicle.getIDList():
                if vid == self.EGO_ID or vid == agent_id:
                    continue
                all_positions.append(np.array(traci.vehicle.getPosition(vid), dtype=float))
        except Exception:
            pass

        if not all_positions:
            return 1.0

        ego_to_agent = agent_pos - ego_pos
        dist_ea = np.linalg.norm(ego_to_agent) + 1e-6

        for occ_pos in all_positions:
            ego_to_occ = occ_pos - ego_pos
            proj = np.dot(ego_to_occ, ego_to_agent) / (dist_ea ** 2)
            if proj < 0.05 or proj > 0.95:
                continue
            closest = ego_pos + proj * ego_to_agent
            lateral_dist = np.linalg.norm(occ_pos - closest)
            if lateral_dist < 3.0:
                return max(0.1, lateral_dist / 3.0)

        return 1.0

    def _get_geom_vis(self, ego: dict) -> tuple[dict, dict]:
        ego_present = self.EGO_ID in traci.vehicle.getIDList()
        edge = traci.vehicle.getRoadID(self.EGO_ID) if ego_present else ""
        lane_pos = traci.vehicle.getLanePosition(self.EGO_ID) if ego_present else 0.0

        # B7: distances along the ego's route from SUMO's real lane lengths and
        # its odometer. The stop line is the end of the start edge, where the
        # junction (and the conflict zone) begins, so d_stop = d_cz; both are 0
        # once the ego is past it. d_exit is the distance to the end of the
        # route and never increases.
        if ego_present:
            travelled = self._route_travelled()
            d_stop = max(0.0, self._route_to_stop - travelled)
            d_cz = d_stop
            d_exit = max(0.0, self._route_to_exit - travelled)
        else:
            d_cz = d_stop = d_exit = 0.0

        v_ego = float(ego.get("v", 0.0))
        psi_dot_ego = float(ego.get("psi_dot", 0.0))
        kappa = psi_dot_ego / max(v_ego, 0.5) if v_ego > 0.5 else 0.0

        e_y = 0.0
        e_psi = 0.0
        try:
            if self.EGO_ID in traci.vehicle.getIDList():
                e_y = traci.vehicle.getLateralLanePosition(self.EGO_ID)
                lane_id = traci.vehicle.getLaneID(self.EGO_ID)
                lane_angle = traci.lane.getShape(lane_id)
                if len(lane_angle) >= 2:
                    seg = np.array(lane_angle[-1]) - np.array(lane_angle[-2])
                    lane_heading = math.atan2(seg[1], seg[0])
                    e_psi = _wrap(ego.get("psi", 0.0) - lane_heading)
        except Exception:
            pass

        if self._ego_start_edge == "stem_in":
            rho_ego_priority = 0.0
            rho_ego_must_yield = 1.0
        elif self.ego_maneuver in ("right_stem", "left_stem"):
            rho_ego_priority = 0.5
            rho_ego_must_yield = 0.5
        else:
            rho_ego_priority = 1.0
            rho_ego_must_yield = 0.0

        geom = {
            "d_stop": d_stop, "d_cz": d_cz, "d_exit": d_exit,
            "kappa": kappa, "e_y": e_y, "e_psi": e_psi,
            "w_lane": 3.5, "g_turn": [0, 0, 1],
            "rho": [rho_ego_priority, rho_ego_must_yield],
        }

        agents = self._get_agents() if not hasattr(self, '_cached_agents') else self._cached_agents
        ego_pos = np.array(ego["p"])

        # alpha_cz: geometric visibility of cross-traffic along the bar road.
        # Sampled as a rectangle along the bar (where conflicting traffic lives),
        # not a square at the junction center. This correctly reflects corner
        # buildings' occluding effect on ego's view of bar traffic.
        cz_cx, cz_cy = self._junction_offset
        CZ_BAR_HALF_LENGTH = 30.0   # extent along bar road (east + west of junction)
        CZ_BAR_HALF_WIDTH = 7.0     # bar road half-width
        n_samples = 20
        visible_count = 0
        for _ in range(n_samples):
            sx = cz_cx + self._env_rng.uniform(-CZ_BAR_HALF_LENGTH, CZ_BAR_HALF_LENGTH)
            sy = cz_cy + self._env_rng.uniform(-CZ_BAR_HALF_WIDTH, CZ_BAR_HALF_WIDTH)
            sample = np.array([sx, sy])
            if not any(self._line_intersects_polygon(ego_pos, sample, occ["corners"])
                       for occ in self._occlusion_polygons):
                visible_count += 1
        alpha_cz = visible_count / n_samples
        alpha_cross = alpha_cz

        # d_occ: distance from ego to nearest static occlusion boundary toward CZ
        d_occ = 200.0
        cz_center = self._junction_offset
        ego_to_cz = cz_center - ego_pos
        ego_to_cz_norm = ego_to_cz / (np.linalg.norm(ego_to_cz) + 1e-6)
        for occ in self._occlusion_polygons:
            corners = occ["corners"]
            n_corners = len(corners)
            for i in range(n_corners):
                p3 = corners[i]
                p4 = corners[(i + 1) % n_corners]
                d = self._ray_polygon_edge_distance(ego_pos, ego_to_cz_norm, p3, p4)
                if d is not None and d < d_occ:
                    d_occ = d

        dt_seen = 0.0
        if agents:
            first_seen_times = [self._agent_first_seen.get(ag["id"], self._step_count) for ag in agents]
            if first_seen_times:
                earliest = min(first_seen_times)
                dt_seen = (self._step_count - earliest) * self.dt

        # sigma_percep: dynamic perception uncertainty based on occlusion
        n_agents_total = len(agents)
        n_occluded = sum(1 for ag in agents if ag.get("nu", 1.0) < 0.5)
        sigma_percep = 0.05 + 0.15 * (n_occluded / max(n_agents_total, 1))

        vis = {
            "alpha_cz": alpha_cz,
            "alpha_cross": alpha_cross,
            "d_occ": d_occ,
            "dt_seen": dt_seen,
            "sigma_percep": sigma_percep,
            "n_occ": sum(1 for ag in agents if ag.get("nu", 1.0) < 0.8),
        }

        # State ablation: zero out visibility features while keeping physical occlusion
        if self._state_ablation == "no_visibility":
            vis = {
                "alpha_cz": 1.0,
                "alpha_cross": 1.0,
                "d_occ": 200.0,
                "dt_seen": 0.0,
                "sigma_percep": 0.05,
                "n_occ": 0.0,
            }

        return geom, vis

    def _get_raw_obs(self) -> dict:
        ego = self._get_ego()
        agents = self._get_agents()
        self._cached_agents = agents

        for ag in agents:
            aid = ag.get("id", "?")
            if aid not in self._agent_first_seen:
                self._agent_first_seen[aid] = self._step_count

        geom, vis = self._get_geom_vis(ego)
        if hasattr(self, '_cached_agents'):
            del self._cached_agents

        raw = {"ego": ego, "agents": agents, "geom": geom, "vis": vis}
        if self._has_pothole:
            raw["d_pothole"] = self._dist_to_pothole(ego["p"])
            raw["in_pothole"] = self._in_pothole(ego["p"])
        else:
            raw["d_pothole"] = 100.0  # sentinel for non-pothole scenarios
        return raw

    def _update_agent_history(self, raw: dict, built: dict):
        ego = raw["ego"]
        p_e = np.array(ego["p"])
        psi_e = float(ego.get("psi", 0))
        v_e = float(ego.get("v", 0))
        v_e_vec = v_e * np.array([np.cos(psi_e), np.sin(psi_e)])
        for ag in raw.get("agents", []):
            aid = ag.get("id", "?")
            if aid not in self._agent_history:
                self._agent_history[aid] = []
            p_i = np.array(ag["p"])
            psi_i = float(ag.get("psi", 0))
            v_i = float(ag.get("v", 0))
            d_cz = float(ag.get("d_cz", 1e6))
            v_i_vec = v_i * np.array([np.cos(psi_i), np.sin(psi_i)])
            R = _rot2d(-psi_e)
            dp = p_i - p_e
            delta_xy = R @ dp
            delta_v = R @ (v_i_vec - v_e_vec)
            delta_psi = _wrap(psi_i - psi_e)
            t_cpa = np.clip(-np.dot(delta_xy, delta_v) / (np.dot(delta_v, delta_v) + 1e-6), 0, 3)
            p_cpa = delta_xy + t_cpa * delta_v
            d_cpa = np.linalg.norm(p_cpa)
            z = [delta_xy[0], delta_xy[1], delta_v[0], delta_v[1], delta_psi, d_cz, d_cpa,
                 ag.get("nu", 1.0), ag.get("sigma", 0.1),
                 ag.get("v", 0.0), ag.get("a", 0.0), ag.get("sigma_driver", 0.15)]
            self._agent_history[aid].append(z)
            if len(self._agent_history[aid]) > 60:
                self._agent_history[aid].pop(0)

    def _get_intent_features(self, built: dict, raw: dict) -> np.ndarray:
        if not self.use_intent or not self._intent_ensemble:
            return np.array([], dtype=np.float32)

        agent_list = raw.get("agents", [])
        ego = raw["ego"]
        p_e = np.array(ego.get("p", [0, 0]))
        v_e = float(ego.get("v", 0))
        psi_e = float(ego.get("psi", 0))
        d_cz_e = float(built.get("s_geom", np.zeros(12))[1])
        eps = 1e-6
        tau_e = tau_np(d_cz_e, v_e)  # B9: capped (unused below)

        # B8: same agents, same slot order as the observation
        sorted_indices = list(built.get("agent_order", []))[:5]

        intent_feats = []
        for idx in sorted_indices:
            ag = agent_list[idx]
            aid = ag.get("id", str(idx))
            hist = self._agent_history.get(aid, [])
            if len(hist) < 2:
                intent_feats.append(np.zeros(6, dtype=np.float32))
                continue
            h = np.array(hist[-min(50, len(hist)):], dtype=np.float32)
            try:
                import torch
                with torch.no_grad():
                    z = torch.FloatTensor(h).unsqueeze(0).to(self._intent_device)
                    ip_acc = None
                    sp_acc = None
                    for m in self._intent_ensemble:
                        ip, sp, _, _ = m(z, None)
                        if ip_acc is None:
                            ip_acc = ip[0, -1].clone()
                            sp_acc = sp[0, -1].clone()
                        else:
                            ip_acc = ip_acc + ip[0, -1]
                            sp_acc = sp_acc + sp[0, -1]
                    n_ens = float(len(self._intent_ensemble))
                    ip_avg = (ip_acc / n_ens).cpu().numpy()
                    sp_avg = (sp_acc / n_ens).cpu().numpy()
                    intent_feats.append(np.concatenate([ip_avg, sp_avg]))
            except Exception:
                intent_feats.append(np.zeros(6, dtype=np.float32))
        while len(intent_feats) < 5:
            intent_feats.append(np.zeros(6, dtype=np.float32))
        return np.concatenate(intent_feats[:5])

    def _augment_state(self, built: dict, raw: dict) -> np.ndarray:
        state = built["state"].astype(np.float32)
        extras = []
        if self.use_intent:
            extras.append(self._get_intent_features(built, raw))
        # ── Phase 2 audit: the `+1` in obs_dim_base = 6+12+6+5*22+1 = 135 ──
        #
        # Semantic name : `d_pothole` (signed Euclidean distance, ego → nearest pothole).
        # Sentinel value: 100.0 m in scenarios without a pothole (1a, 1b, 1c, 2, 3,
        #                 2_dense, 3_dense). Sentinel matches the PDE-state convention.
        # Purpose       : cross-scenario obs_dim invariance — observation_space.shape[0]
        #                 stays at 135 (or 165 with intent) regardless of pothole presence.
        # Documented at : env/sumo_env.py:150 (dim declaration) and here (concat site).
        # YAML anchor   : env.obs_dim_base == 135 in config_frozen_v1.yaml.
        extras.append(np.array([raw.get("d_pothole", 100.0)], dtype=np.float32))
        if extras:
            state = np.concatenate([state] + extras)
        return state

    def _compute_ttc_min(self) -> float:
        ego = self._get_ego()
        agents = self._get_agents()
        ttc = T_CAP
        v_e = ego["v"] * np.array([np.cos(ego["psi"]), np.sin(ego["psi"])])
        for ag in agents:
            dp = np.array(ag["p"]) - ego["p"]
            v_i = ag["v"] * np.array([np.cos(ag["psi"]), np.sin(ag["psi"])])
            dv = v_i - v_e
            ttc = min(ttc, ttc_np(dp[0], dp[1], dv[0], dv[1]))  # B3
        return ttc

    PED_SCRIPT_RADIUS = 12.0  # m from the junction centre where scripted styles act

    def _apply_ped_behavior(self):
        """Apply the scripted pedestrian styles (stop_midway, hesitant).

        B4: "near the junction" is measured from the junction centre
        (self._junction_offset), not from the origin, and every pedestrian
        with a scripted style is handled, each with its own state.
        """
        if not self._behavior:
            return
        configs = {"ped0": self._behavior.pedestrian, "ped1": self._behavior.pedestrian2,
                   "ped2": self._behavior.pedestrian3}
        present = set(traci.person.getIDList())
        for pid, pb in configs.items():
            if pb is None or pid not in present or not (pb.stop_midway or pb.hesitant):
                continue
            st = self._ped_script_state.setdefault(pid, {"phase": 0, "counter": 0})
            ped_pos = np.asarray(traci.person.getPosition(pid), dtype=float)
            near_center = float(np.linalg.norm(ped_pos - self._junction_offset)) < self.PED_SCRIPT_RADIUS

            if pb.stop_midway:
                # phase 0: walking; 1: stopped; 2: done (resumed)
                if st["phase"] == 0 and near_center:
                    st["phase"], st["counter"] = 1, int(round(pb.stop_duration / self.dt))
                    self._set_person_speed(pid, 0.0)
                elif st["phase"] == 1:
                    st["counter"] -= 1
                    if st["counter"] <= 0:
                        st["phase"] = 2
                        self._set_person_speed(pid, pb.ped_speed)
            elif pb.hesitant:
                # phase 0: walking; 1: stopped 1.5 s; 2: creeping at 30 % for 1 s; 3: done
                if st["phase"] == 0 and near_center:
                    st["phase"], st["counter"] = 1, int(round(1.5 / self.dt))
                    self._set_person_speed(pid, 0.0)
                elif st["phase"] == 1:
                    st["counter"] -= 1
                    if st["counter"] <= 0:
                        st["phase"], st["counter"] = 2, int(round(1.0 / self.dt))
                        self._set_person_speed(pid, pb.ped_speed * 0.3)
                elif st["phase"] == 2:
                    st["counter"] -= 1
                    if st["counter"] <= 0:
                        st["phase"] = 3
                        self._set_person_speed(pid, pb.ped_speed)

    @staticmethod
    def _set_person_speed(pid: str, speed: float) -> None:
        try:
            traci.person.setSpeed(pid, float(speed))
        except Exception:
            pass

    def _apply_action(self, action: int):
        """Apply RL action to ego vehicle. Actions are behavioral modes."""
        if self.EGO_ID not in traci.vehicle.getIDList():
            return
        v = traci.vehicle.getSpeed(self.EGO_ID)
        if action == 0:     # STOP: controlled braking
            traci.vehicle.slowDown(self.EGO_ID, max(0, v - 5.0 * self.dt), self.dt)
        elif action == 1:   # CREEP: regulate toward ~1 m/s
            target_v = 1.0
            if v < target_v:
                new_v = min(target_v, v + 0.5 * self.dt)
            else:
                new_v = max(target_v, v - 1.0 * self.dt)
            traci.vehicle.slowDown(self.EGO_ID, max(0, new_v), self.dt)
        elif action == 2:   # YIELD: gentle deceleration
            traci.vehicle.slowDown(self.EGO_ID, max(0, v - 0.5 * self.dt), self.dt)
        elif action == 3:   # GO: accelerate at 2.0 m/s^2
            traci.vehicle.setSpeed(self.EGO_ID, min(13.89, v + 2.0 * self.dt))
        else:               # ABORT: emergency braking (harder than STOP)
            traci.vehicle.slowDown(self.EGO_ID, max(0, v - 8.0 * self.dt), self.dt)

    def _ego_must_yield(self, current_edge: str) -> bool:
        """True until the ego is on its exit edge (B5).

        Who has priority is encoded per agent in pi_ROW (vehicles:
        vehicle_priority_over_ego; pedestrians: 1.0 on a crossing), so the
        right-of-way penalty only needs to know that the ego has not yet left
        the junction.
        """
        return bool(current_edge) and current_edge != self._ego_exit_edge

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._apply_action(action)
        self._apply_ped_behavior()
        n_steps = max(1, int(self.dt / 0.1))
        for _ in range(n_steps):
            traci.simulationStep()
            # B11: SUMO lists a vehicle as arrived in the step it reaches the
            # end of its route
            if self.EGO_ID in traci.simulation.getArrivedIDList():
                self._ego_arrived = True
        self._step_count += 1

        sumo_collision, sumo_collision_agent = self._check_collision_sumo()
        raw = self._get_raw_obs()
        built = self.state_builder.build(raw, self._prev_ego)
        self._update_agent_history(raw, built)
        state = self._augment_state(built, raw)
        ego = raw["ego"]
        agents = raw["agents"]
        self._prev_ego = {"a": ego.get("a", 0), "psi_dot": ego.get("psi_dot", 0.0)}
        self._prev_psi = ego.get("psi", self._prev_psi)

        ttc_min = self._compute_ttc_min()
        d_coll = self.reward_cfg.get("d_coll", 2.0)
        ego_present = self.EGO_ID in traci.vehicle.getIDList()

        # B2: a collision is body contact, or a collision SUMO reports. The old
        # 2 m test from the front-bumper point is kept as a non-terminal near miss.
        near_miss = False
        contact_agent = None
        if ego_present:
            for ag in agents:
                if np.linalg.norm(np.array(ag["p"]) - ego["p"]) < d_coll:
                    near_miss = True
                    break
            contact_agent = self._check_contact(ego, agents)
        if near_miss:
            self._near_miss_count += 1
        contact_collision = contact_agent is not None
        collision = sumo_collision or contact_collision
        collision_agent_id = sumo_collision_agent or contact_agent
        if collision:
            self._collision_flag = True

        # --- Termination & success detection (before reward so success bonus applies) ---
        # B7/B11: success = the ego arrived at the end of its route (SUMO's
        # arrival list). v1's on-exit-edge test used nominal lengths and could
        # never be met, and it counted any disappearance of the ego as success.
        success = (not collision) and self._ego_arrived
        # The ego left the simulation without arriving (e.g. teleported or
        # removed by SUMO): an error, not an outcome. The episode is cut off
        # (truncated, so learning bootstraps instead of assuming a zero future)
        # and reported as info["ego_lost"], not as success or timeout.
        ego_lost = (not collision) and (not ego_present) and (not self._ego_arrived)
        if ego_lost:
            print(f"[B11] ego left the simulation without arriving "
                  f"({self.scenario_name}/{self.ego_maneuver}, step {self._step_count})", flush=True)
        terminated = collision or success
        truncated = (not terminated) and (ego_lost or self._step_count >= self.max_steps)

        # --- Reward computation ---
        ego_v = traci.vehicle.getSpeed(self.EGO_ID) if ego_present else 0.0
        prog = ego_v * self.dt if ego_present else 0.1
        r = self.reward_cfg["w_prog"] * prog + self.reward_cfg["w_time"] * self.dt
        # Phase 31 Stage 1 fix: speed-gate w_risk so a stopped ego near agents
        # is not penalised. Risk = anticipated collision risk and requires speed.
        if ttc_min < self.reward_cfg["ttc_thr"] and ego_v > 0.5:
            r += self.reward_cfg["w_risk"]
        if collision:
            r += self.reward_cfg["w_coll"]
        if self._has_pothole and raw.get("in_pothole", False):
            r += self.reward_cfg["w_pothole"]
        if action == 4:
            r += self.reward_cfg.get("w_abort_comfort", -0.5)
        if success:
            # Phase 31 Stage 1B fix: success bonus default increased from +10 to +200.
            r += self.reward_cfg.get("w_success", 200.0)

        # Phase 31 Stage 1D fix: potential-based reward shaping per Ng, Harada,
        # Russell (ICML 1999), finite-horizon form per Wiewiora (JAIR 2003).
        # F(s, a, s') = gamma_shaping * Phi(s') - Phi(s); Phi(s) = -d_route(s).
        # gamma_shaping = 1 makes the cumulative shaping telescope to
        # Phi(s_T) - Phi(s_0) = d_route(s_0) - d_route(s_T) over any episode,
        # eliminating the drift term that Stage 1C's gamma=0.99 allowed the
        # agent to reward-hack. d_route is the actual SUMO driving distance
        # along the assigned maneuver route — the agent must drive THROUGH
        # the intersection, not hover near it.
        d_curr = self._compute_d_route_to_exit()
        gamma_shaping = float(self.reward_cfg.get("gamma_shaping", 1.0))
        w_shaping = float(self.reward_cfg.get("w_shaping", 3.0))
        shaping_step = gamma_shaping * (-d_curr) - (-self._distance_to_exit_prev)
        shaping_weighted = w_shaping * shaping_step
        r += shaping_weighted
        self._cum_shaping_episode += shaping_weighted
        self._distance_to_exit_prev = d_curr

        # Action switching penalty
        if self._prev_action is not None and action != self._prev_action:
            r += self.reward_cfg.get("w_switch", -0.05)

        # ROW violation penalty
        row_penalty = False
        if ego_present and not collision:
            ego_edge = traci.vehicle.getRoadID(self.EGO_ID)
            if self._ego_must_yield(ego_edge):
                for ag in agents:
                    ag_dist = np.linalg.norm(np.array(ag["p"]) - ego["p"])
                    if ag_dist < 15.0 and ag.get("pi_row", 0) > 0.5:
                        d_cz_ego = built["s_geom"][1]
                        if d_cz_ego < 3.0 and ego["v"] > 1.0:
                            r += self.reward_cfg.get("w_rule", -2.0)
                            row_penalty = True
                            break

        prev_action_for_info = self._prev_action  # capture before overwriting
        self._prev_action = action

        # --- Info dict ---
        ego_action_name = ACTION_NAMES[action] if 0 <= action < len(ACTION_NAMES) else "UNKNOWN"
        nearest_agent_dist = float("inf")
        if ego_present:
            for ag in agents:
                d = np.linalg.norm(np.array(ag["p"]) - ego["p"])
                nearest_agent_dist = min(nearest_agent_dist, d)

        info = {
            "raw_obs": raw, "built": built,
            "ttc_min": ttc_min,
            "collision": collision,
            "sumo_collision": sumo_collision,
            "contact_collision": contact_collision,
            "collision_agent_id": collision_agent_id if collision else None,
            "near_miss": near_miss,
            "row_penalty": row_penalty,
            "near_miss_count": self._near_miss_count,
            "in_pothole": raw.get("in_pothole", False),
            "behavior": self._behavior,
            "action_name": ego_action_name,
            "ego_speed": ego.get("v", 0.0),
            "nearest_agent_dist": nearest_agent_dist,
            "ego_missing": not ego_present,
            "ego_arrived": self._ego_arrived,
            "ego_lost": ego_lost,
            "success": success,
            "timeout": bool(truncated and not terminated and not ego_lost),
            "aborted": False,
            "prev_action": prev_action_for_info,
        }
        return state.astype(np.float32), float(r), terminated, truncated, info

    def close(self):
        self._close_sumo()
