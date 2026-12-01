"""B2: a collision is body contact (or a SUMO-reported collision); the 2 m test is a near miss."""

import math
import os
import shutil

import numpy as np
import pytest

from env.contact import EGO_MARGIN, PED_RADIUS, disc_touches_rect, rects_overlap, vehicle_rect

EGO_L, EGO_W = 4.0, 1.8


def test_pedestrian_passing_stopped_ego_is_near_miss_not_contact():
    """Stopped ego heading east, front bumper at the origin; a pedestrian walks
    past 1.92 m from the lane centre (the right-turn exit geometry)."""
    ego = vehicle_rect(np.zeros(2), 0.0, EGO_L, EGO_W, margin=EGO_MARGIN)
    near, contact = 0, 0
    for x in np.arange(-8.0, 8.0, 0.13):  # ~1.3 m/s at 0.1 s steps
        p = np.array([x, 1.92])
        near += int(np.linalg.norm(p) < 2.0)
        contact += int(disc_touches_rect(p, PED_RADIUS, ego))
    assert contact == 0
    assert near > 0


def test_pedestrian_touching_ego_side_is_contact():
    ego = vehicle_rect(np.zeros(2), 0.0, EGO_L, EGO_W, margin=EGO_MARGIN)
    assert disc_touches_rect(np.array([-2.0, 0.9 + EGO_MARGIN + PED_RADIUS - 0.01]), PED_RADIUS, ego)
    assert not disc_touches_rect(np.array([-2.0, 0.9 + EGO_MARGIN + PED_RADIUS + 0.01]), PED_RADIUS, ego)


def test_rectangles():
    ego = vehicle_rect(np.zeros(2), 0.0, EGO_L, EGO_W)
    # car directly ahead, rear bumper 0.1 m beyond the ego's front bumper: no overlap
    assert not rects_overlap(ego, vehicle_rect(np.array([4.6, 0.0]), 0.0, 4.5, 1.8))
    # rear bumper 0.1 m behind the ego's front bumper: overlap
    assert rects_overlap(ego, vehicle_rect(np.array([4.4, 0.0]), 0.0, 4.5, 1.8))
    # crossing car (heading north) whose body covers the ego's front-left corner
    assert rects_overlap(ego, vehicle_rect(np.array([-0.5, 2.0]), math.pi / 2, 4.5, 1.8))
    # same car further north: its body spans y = 1.5..6.0, clear of the ego (|y| <= 0.9)
    assert not rects_overlap(ego, vehicle_rect(np.array([-0.5, 6.0]), math.pi / 2, 4.5, 1.8))
    # adjacent lane, side by side, 3.5 m apart: clear
    assert not rects_overlap(ego, vehicle_rect(np.array([0.0, 3.5]), 0.0, 4.5, 1.8))


needs_sumo = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)


@needs_sumo
def test_ego_driven_into_stopped_car_collides_within_one_step_of_contact():
    import traci
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1d", ego_maneuver="stem_right", seed=3)  # 1d: no other road users
    try:
        env.reset()
        lane = traci.vehicle.getLaneID(env.EGO_ID)
        ego_pos = traci.vehicle.getLanePosition(env.EGO_ID)
        traci.route.add("blk_route", [traci.vehicle.getRoadID(env.EGO_ID)])
        traci.vehicle.add("blocker", "blk_route", typeID="CarOther", departPos=str(ego_pos + 20.0), departLane=lane.rsplit("_", 1)[1])
        traci.vehicle.setSpeedMode("blocker", 0)
        traci.vehicle.setSpeed("blocker", 0.0)
        blocker_len = None
        first_contact, flagged = None, None
        for k in range(1, 200):
            _, _, term, trunc, info = env.step(3)  # GO
            if blocker_len is None and "blocker" in traci.vehicle.getIDList():
                blocker_len = traci.vehicle.getLength("blocker")
            if "blocker" in traci.vehicle.getIDList() and env.EGO_ID in traci.vehicle.getIDList():
                gap = (traci.vehicle.getLanePosition("blocker") - blocker_len) - traci.vehicle.getLanePosition(env.EGO_ID)
                if first_contact is None and gap <= 0.0:
                    first_contact = k
            if info["collision"]:
                flagged = k
                assert info["collision_agent_id"] == "blocker"
                break
            if term or trunc:
                break
    finally:
        env.close()
    assert flagged is not None, "driving into a stopped car was never flagged"
    # the 0.3 m margin may flag one step early; contact must not go unflagged for more than one step
    assert first_contact is None or abs(flagged - first_contact) <= 1


@needs_sumo
def test_waiting_ego_near_pedestrians_is_not_a_collision():
    """1b/stem_right: creep up, then wait at the junction. v1 counted most such
    episodes as collisions (pedestrians within 2 m of the front bumper)."""
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1b", ego_maneuver="stem_right", seed=21)
    eps = near_eps = coll_eps = 0
    try:
        for _ in range(4):
            env.reset()
            eps += 1
            near_ep = False
            for t in range(400):
                _, _, term, trunc, info = env.step(1 if t < 120 else 0)  # CREEP, then STOP
                near_ep |= info["near_miss"]
                if term or trunc:
                    coll_eps += int(info["collision"])
                    break
            near_eps += int(near_ep)
    finally:
        env.close()
    assert coll_eps == 0
