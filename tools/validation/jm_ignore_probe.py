"""N1 evidence: SUMO's jmIgnoreFoeProb, set on a vehicle type, makes a left-turning
car (right_in -> stem_out) cut in front of a priority car (left_in -> right_out).
Usage: python tools/validation/jm_ignore_probe.py scenarios/sumo_3/t.sumocfg
Prints cut-ins and collisions over 48 timings per probability."""
import sys, traci, sumolib, numpy as np
cfg = sys.argv[1]
SINGULAR = True
def run(p, speed, dA, seed):
    traci.start([sumolib.checkBinary("sumo"), "-c", cfg, "--seed", str(seed), "--no-step-log", "true", "--no-warnings", "true",
                 "--collision.check-junctions", "true", "--collision.action", "warn"])
    traci.route.add("rA", ["left_in", "right_out"]); traci.route.add("rB", ["right_in", "stem_out"])
    tB = "CarOther"
    if p > 0:
        tB = "CarOther_jm"; traci.vehicletype.copy("CarOther", tB)
        traci.vehicletype.setParameter(tB, "junctionModel.jmIgnoreFoeProb", str(p))
        traci.vehicletype.setParameter(tB, "junctionModel.jmIgnoreFoeSpeed", str(speed))
    L = traci.lane.getLength("right_in_0")
    traci.vehicle.add("A", "rA", depart="0", typeID="Car", departPos=str(L - dA), departSpeed="8", departLane="2")
    traci.vehicle.add("B", "rB", depart="0", typeID=tB, departPos=str(L - 8), departSpeed="0", departLane="2")
    traci.vehicle.setSpeedMode("A", 0); traci.vehicle.setSpeed("A", 8)
    if SINGULAR:  # what the env does after add: forces a per-vehicle type copy
        traci.vehicle.setMaxSpeed("B", 13.0); traci.vehicle.setAccel("B", 2.5); traci.vehicle.setImperfection("B", 0.15)
        if p > 0 and seed == 0 and dA == 14:
            print("  B type:", traci.vehicle.getTypeID("B"), "prob:", traci.vehicletype.getParameter(traci.vehicle.getTypeID("B"), "junctionModel.jmIgnoreFoeProb"))
    fA = fB = None; coll = 0; dmin = 1e9
    for t in range(1, 250):
        traci.simulationStep(); ids = traci.vehicle.getIDList()
        coll |= int(len(traci.simulation.getCollidingVehiclesIDList()) > 0)
        if "A" in ids and "B" in ids:
            dmin = min(dmin, float(np.linalg.norm(np.subtract(traci.vehicle.getPosition("A"), traci.vehicle.getPosition("B")))))
        if "A" in ids and traci.vehicle.getRoadID("A") == "right_out" and fA is None: fA = t
        if "B" in ids and traci.vehicle.getRoadID("B") == "stem_out" and fB is None: fB = t
        if not ids: break
    traci.close()
    return (fB is not None and (fA is None or fB < fA)), coll, dmin
for speed in (50.0,):
    for p in (0.0, 0.05, 0.1, 0.2, 1.0):
        r = [run(p, speed, dA, s) for dA in range(14, 60, 3) for s in range(3)]
        print(f"ignoreFoeSpeed={speed:4.0f} p={p:4.2f}: B cuts in first {sum(x[0] for x in r):2d}/{len(r)}, "
              f"collisions {sum(x[1] for x in r)}, near (<3 m) {sum(x[2] < 3 for x in r)}")
