"""
sims/basic_sim.py

Simple 3D RK4 integrator demo for:
- one massive planet at origin
- one rover (mass small) with initial pos/vel
- one asteroid (moving sphere)
- simple sphere-sphere collision detection and basic deflection response

Outputs: frontend/trajectory.json
Units: scaled for demo visibility.
"""

import numpy as np
import json
import os

OUT_JSON = os.path.join(os.path.dirname(__file__), "..", "frontend", "trajectory.json")

# Simulation parameters (tweak these)
G = 1.0
planet = {
    "pos": np.array([0.0, 0.0, 0.0]),
    "mass": 10000.0,
    "radius": 10.0
}

rover = {
    "pos": np.array([-60.0, 25.0, 0.0]),
    "vel": np.array([5.0, -1.0, 0.1]),
    "r": 1.2,
    "mass": 1.0
}

asteroid = {
    "pos": np.array([-10.0, -20.0, 0.0]),
    "vel": np.array([0.5, 1.2, 0.0]),
    "r": 3.5,
    "mass": 50.0
}

dt = 0.1
steps = 4000
restitution = 0.6
mu = 0.02

def grav_acc(pos, bodies):
    a = np.zeros(3)
    for b in bodies:
        r = b["pos"] - pos
        rr = np.linalg.norm(r) + 1e-9
        a += G * b["mass"] * r / (rr**3)
    return a

def rk4_step(pos, vel, dt, bodies, thrust=np.zeros(3)):
    def deriv(p, v):
        return v, grav_acc(p, bodies) + thrust

    k1_v, k1_a = deriv(pos, vel)
    p2 = pos + k1_v * (dt/2.0)
    v2 = vel + k1_a * (dt/2.0)
    k2_v, k2_a = deriv(p2, v2)

    p3 = pos + k2_v * (dt/2.0)
    v3 = vel + k2_a * (dt/2.0)
    k3_v, k3_a = deriv(p3, v3)

    p4 = pos + k3_v * dt
    v4 = vel + k3_a * dt
    k4_v, k4_a = deriv(p4, v4)

    pos_new = pos + dt*(k1_v + 2*k2_v + 2*k3_v + k4_v)/6.0
    vel_new = vel + dt*(k1_a + 2*k2_a + 2*k3_a + k4_a)/6.0
    return pos_new, vel_new

def check_collision(a_pos, a_r, b_pos, b_r):
    d = np.linalg.norm(a_pos - b_pos)
    return d <= (a_r + b_r), d

def resolve_collision(rover_pos, rover_vel, rover_r, rover_mass, obj_pos, obj_vel, obj_r, obj_mass,
                      restitution=0.6, mu=0.02):
    n = rover_pos - obj_pos
    n_norm = np.linalg.norm(n) + 1e-9
    n_hat = n / n_norm
    v_rel = rover_vel - obj_vel
    v_rel_n = np.dot(v_rel, n_hat)
    inv_m = 1.0/rover_mass + 1.0/obj_mass
    j = -(1.0 + restitution) * v_rel_n / inv_m
    impulse = j * n_hat
    rover_vel_new = rover_vel + impulse / rover_mass
    obj_vel_new = obj_vel - impulse / obj_mass
    v_n_vec = n_hat * np.dot(rover_vel_new, n_hat)
    v_t_vec = rover_vel_new - v_n_vec
    rover_vel_new = -restitution * v_n_vec + (1.0 - mu) * v_t_vec
    return rover_vel_new, obj_vel_new

def simulate():
    bodies = [planet]
    pos = rover["pos"].copy()
    vel = rover["vel"].copy()
    ast_pos = asteroid["pos"].copy()
    ast_vel = asteroid["vel"].copy()

    traj = []
    events = []
    collision_happened = False
    collision_info = None

    for step in range(steps):
        t = step * dt
        pos, vel = rk4_step(pos, vel, dt, bodies + [{"pos": ast_pos, "mass": asteroid["mass"]}])
        ast_pos, ast_vel = rk4_step(ast_pos, ast_vel, dt, bodies + [{"pos": pos, "mass": rover["mass"]}])

        coll, dist = check_collision(pos, rover["r"], ast_pos, asteroid["r"])
        if coll and not collision_happened:
            collision_happened = True
            rover_vel_new, ast_vel_new = resolve_collision(pos, vel, rover["r"], rover["mass"],
                                                           ast_pos, ast_vel, asteroid["r"], asteroid["mass"],
                                                           restitution=restitution, mu=mu)
            vel = rover_vel_new
            ast_vel = ast_vel_new
            collision_info = {
                "time": t,
                "rover_pos": pos.tolist(),
                "asteroid_pos": ast_pos.tolist(),
                "distance": float(dist),
                "step": int(step)
            }
            events.append({"type": "collision", "info": collision_info})

        traj.append({
            "t": t,
            "pos": pos.tolist(),
            "vel": vel.tolist(),
            "ast_pos": ast_pos.tolist(),
            "ast_vel": ast_vel.tolist()
        })

    target = np.array([40.0, -5.0, 0.0])
    arrival_idx = None
    arrival_tol = 3.0
    for i, s in enumerate(traj):
        if np.linalg.norm(np.array(s["pos"]) - target) <= arrival_tol:
            arrival_idx = i
            events.append({"type": "arrival", "time": s["t"], "pos": s["pos"]})
            break

    out = {
        "meta": {
            "dt": dt,
            "steps": steps,
            "planet": {"pos": planet["pos"].tolist(), "mass": planet["mass"], "radius": planet["radius"]},
            "rover": {"r": rover["r"], "mass": rover["mass"]},
            "asteroid": {"r": asteroid["r"], "mass": asteroid["mass"]}
        },
        "trajectory": traj,
        "events": events,
        "collision": collision_info,
        "arrival_idx": arrival_idx
    }

    out_dir = os.path.dirname(OUT_JSON)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Wrote {OUT_JSON}")
    if collision_info:
        print("Collision occurred at t = {:.3f}".format(collision_info["time"]))
    if arrival_idx is not None:
        print("Arrival detected at t = {:.3f}".format(traj[arrival_idx]["t"]))

if __name__ == "__main__":
    simulate()
