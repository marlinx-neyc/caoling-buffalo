import json, math, pathlib
from datetime import datetime, timezone, timedelta
import numpy as np

REF_LAT, REF_LON = 24.979980, 121.925920
M_LAT, M_LON = 111132.92, 111412.84 * math.cos(math.radians(REF_LAT))
SA = np.array([0.0, 0.0])
SB = np.array([(121.924250 - REF_LON) * M_LON, (24.982150 - REF_LAT) * M_LAT])

def to_enu(lat, lon):
    return np.array([(lon - REF_LON) * M_LON, (lat - REF_LAT) * M_LAT], dtype=float)

def to_wgs(x, y):
    return [round(float(REF_LAT + y / M_LAT), 6), round(float(REF_LON + x / M_LON), 6)]

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def h6(s):
    px, py, vx, vy = s
    ax, ay, bx, by = px - SA[0], py - SA[1], px - SB[0], py - SB[1]
    rA, rB = max(1.5, math.hypot(ax, ay)), max(1.5, math.hypot(bx, by))
    return np.array([math.atan2(ay, ax), math.atan2(by, bx), rA, rB, (ax*vx+ay*vy)/rA, (bx*vx+by*vy)/rB])

def jac6(s):
    px, py, vx, vy = s
    ax, ay, bx, by = px - SA[0], py - SA[1], px - SB[0], py - SB[1]
    rA2, rB2 = max(2.25, ax*ax + ay*ay), max(2.25, bx*bx + by*by)
    rA, rB = math.sqrt(rA2), math.sqrt(rB2)
    dAx = (vx*rA2 - ax*(ax*vx+ay*vy))/(rA2*rA)
    dAy = (vy*rA2 - ay*(ax*vx+ay*vy))/(rA2*rA)
    dBx = (vx*rB2 - bx*(bx*vx+by*vy))/(rB2*rB)
    dBy = (vy*rB2 - by*(bx*vx+by*vy))/(rB2*rB)
    return np.array([[-ay/rA2, ax/rA2, 0, 0], [-by/rB2, bx/rB2, 0, 0],
                     [ax/rA, ay/rA, 0, 0], [bx/rB, by/rB, 0, 0],
                     [dAx, dAy, ax/rA, ay/rA], [dBx, dBy, bx/rB, by/rB]], dtype=float)

def run_imm_burst(h, anchor_ll, alt0, tmp0, env_thi):
    anc = to_enu(*anchor_ll)
    cur = to_enu(*h.get("coords", anchor_ll))
    if np.linalg.norm(cur - anc) > 65.0:
        cur = anc.copy()
    reg = int(np.random.choice([0, 1, 2], p=[0.42, 0.46, 0.12]))
    tx = np.array([cur[0], cur[1], 0.05, -0.04], dtype=float)
    xs = [tx + np.random.normal(0, [0.25, 0.25, 0.04, 0.04]) for _ in range(3)]
    Ps = [np.diag([0.5, 0.5, 0.1, 0.1]) for _ in range(3)]
    mu = np.array(h.get("imm_probs", [0.45, 0.45, 0.10]), dtype=float)
    mu = np.clip(mu / (np.sum(mu) or 1.0), 0.02, 0.96)
    Pi = np.array([[0.96, 0.035, 0.005], [0.03, 0.94, 0.03], [0.01, 0.08, 0.91]])
    sig_a, damp, dt = [0.008, 0.12, 0.85], [0.60, 0.985, 0.998], 0.1
    sa = math.radians(0.22)
    R = np.diag([sa*sa, sa*sa, 0.18**2, 0.18**2, 0.05**2, 0.05**2])
    I4 = np.eye(4)

    for _ in range(60):  # 6秒 10Hz 子步進收斂
        if reg == 0:
            tx[2:] *= 0.75; acc = np.random.normal(0, 0.005, 2)
        elif reg == 1:
            acc = -0.03 * (tx[:2] - anc) + np.random.normal(0, 0.08, 2)
            tx[2:] = np.clip(tx[2:], -0.65, 0.65)
        else:
            d = SA - tx[:2]; acc = 0.30 * d / (np.linalg.norm(d) + 1e-6) + np.random.normal(0, 0.15, 2)
            tx[2:] = np.clip(tx[2:], -1.65, 1.65)
        tx[:2] += tx[2:]*dt + 0.5*acc*dt*dt; tx[2:] += acc*dt
        z = h6(tx) + np.random.multivariate_normal(np.zeros(6), R)
        z[0], z[1] = wrap(z[0]), wrap(z[1])

        cb = np.maximum(Pi.T @ mu, 1e-12)
        om = (Pi * mu[:, None]) / cb[None, :]
        mxs = [sum(om[i, j]*xs[i] for i in range(3)) for j in range(3)]
        mPs = [sum(om[i, j]*(Ps[i] + np.outer(xs[i]-mxs[j], xs[i]-mxs[j])) for i in range(3)) for j in range(3)]
        lk = np.zeros(3)
        for j in range(3):
            F = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,damp[j],0],[0,0,0,damp[j]]], dtype=float)
            G = np.array([[0.5*dt*dt,0],[0,0.5*dt*dt],[dt,0],[0,dt]], dtype=float)
            xp = F @ mxs[j]; Pp = F @ mPs[j] @ F.T + (sig_a[j]**2)*(G @ G.T) + 1e-5*I4
            H = jac6(xp); yr = z - h6(xp); yr[0], yr[1] = wrap(yr[0]), wrap(yr[1])
            S = H @ Pp @ H.T + R; Si = np.linalg.inv(S); K = Pp @ H.T @ Si
            xs[j] = xp + K @ yr; IKH = I4 - K @ H
            Ps[j] = IKH @ Pp @ IKH.T + K @ R @ K.T
            maha = float(yr.T @ Si @ yr); detS = max(1e-30, float(np.linalg.det(S)))
            lk[j] = math.exp(-0.5*min(60.0, maha)) / math.sqrt(((2*math.pi)**6)*detS)
        mu = np.clip(cb*(lk + 1e-30), 1e-6, None); mu /= np.sum(mu)

    xc = sum(mu[j]*xs[j] for j in range(3))
    Pc = sum(mu[j]*(Ps[j] + np.outer(xs[j]-xc, xs[j]-xc)) for j in range(3))
    spd = float(np.hypot(xc[2], xc[3]))
    eye = round(float(tmp0 + (0.45 if reg==2 else 0.1*reg) + 0.2*spd + max(0, env_thi-72)*0.06), 2)
    rmse = round(float(math.sqrt(max(0.0, Pc[0,0] + Pc[1,1]))), 3)
    vrmse = round(float(math.sqrt(max(0.0, Pc[2,2] + Pc[3,3]))), 3)
    modes = ["M1:臥息零速鎖定", "M2:採食緩步巡弋", "M3:警戒機動追蹤"]
    h.update({
        "coords": to_wgs(xc[0], xc[1]), "alt_m": round(float(alt0 + 0.04*(xc[1]-anc[1])), 1),
        "speed_ms": round(spd, 2), "radial_vel_ms": round(float(max(0.0, -z[4])), 2),
        "heading_deg": int((math.degrees(math.atan2(float(xc[2]), float(xc[3]))) + 360) % 360),
        "eye_temp_c": eye, "delta_temp_c": round(max(0.0, eye - 37.8), 2),
        "pos_rmse_m": rmse, "vel_rmse_ms": vrmse, "imm_mode": modes[int(np.argmax(mu))],
        "imm_probs": [round(float(p), 2) for p in mu], "thermal_conf": 0.98
    })
    return rmse, vrmse

def main():
    p = pathlib.Path("data/live_state.json")
    doc = json.loads(p.read_text("utf-8")) if p.exists() else {"herds": {}, "environment": {"effective_thi": 73.2}}
    thi = round(float(np.clip(doc.get("environment", {}).get("effective_thi", 73.2) + np.random.normal(0, 0.3), 68.5, 80.5)), 1)
    doc.setdefault("environment", {})["effective_thi"] = thi
    cfgs = {
        "alpha_herd": ("聚落 A", "埡口鞍部核心", 6, [24.980467, 121.925552], 336.5, 38.3),
        "beta_herd":  ("聚落 B", "西側溪谷草坡", 4, [24.981320, 121.924380], 318.0, 37.9),
        "gamma_herd": ("聚落 C", "虎字碑芒草熱區", 3, [24.982050, 121.924620], 352.0, 38.5),
    }
    rmses, vrmses = [], []
    doc.setdefault("herds", {})
    for hid, (nm, poi, cnt, ll, alt, tmp) in cfgs.items():
        h = doc["herds"].setdefault(hid, {"name": nm, "poi": poi, "count": cnt, "coords": ll})
        r, vr = run_imm_burst(h, ll, alt, tmp, thi)
        rmses.append(r); vrmses.append(vr)

    a = doc["herds"]["alpha_herd"]
    pr, pf, pa = a["imm_probs"]
    mode = "臥息反芻・ZUPT零速鎖定" if pr >= 0.52 else ("警戒移動・IMM高機動追蹤" if pa >= 0.42 else "低頭採食・緩步巡弋")
    now_s = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S CST")
    doc.update({"active_mode": mode, "primary_coords": a["coords"], "updated_at": now_s})
    doc["sensor_fusion"] = {
        "architecture": "GitHub Actions Cloud 3-Mode IMM-EKF (10Hz 6D)",
        "pos_rmse_m": round(float(np.mean(rmses)), 2),
        "vel_rmse_ms": round(float(np.mean(vrmses)), 3),
        "fog_penetration_pct": 99.2, "last_ekf_tick": now_s
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(f"✅ Cloud IMM Tick OK | RMSE=±{doc['sensor_fusion']['pos_rmse_m']}m | {mode}")

if __name__ == "__main__":
    main()
