"""Pre-training check: is the cosoccer scene placement reasonable?

Loads the recorded+filtered kicked-ball trajectories and produces three
diagnostic plots + a text summary so you can eyeball whether the kicker /
keeper / ball / catch-window geometry is consistent before keeper training.

Plots:
  1. Keeper-local (ky, kz) at the keeper plane, crossings overlaid on the
     6 TRAIN catch windows. Confirms the filter kept balls that land in windows.
  2. Env-local top-down (bx, by): kicker, keeper, ball aim point, goal line,
     and the 6 windows transformed into env-local. Confirms the keeper stands
     where its windows cover the ball-crossing region.
  3. Env-local side view at the keeper plane (bx, bz): windows + crossings.

No Isaac Sim needed; reads only the .pt file + the config constants.

Example:
  python scripts/inspect_scene_placement.py \
    --raw logs/kicked_balls_53000.pt \
    --filtered logs/kicked_balls_53000_train.pt \
    --out logs/scene_placement_53000.png
"""

import argparse
import os

import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# --- cosoccer env constants (kick_vs_gk_env_cfg.py) ---
KEEPER_OFFSET_X = 1.0
KEEPER_OFFSET_Y = -11.5
DESTINATION_CENTER_X = 0.0
DESTINATION_CENTER_Y = -5.0
GOAL_LINE_Y = KEEPER_OFFSET_Y

# --- keeper-local -> env-local mapping (record_kicked_balls.py) ---
#   kx = by - KEEPER_OFFSET_Y ; ky = -(bx - KEEPER_OFFSET_X) ; kz = bz
#   => by = kx + KEEPER_OFFSET_Y ; bx = KEEPER_OFFSET_X - ky ; bz = kz
def kl_to_env(kx, ky, kz):
    return (KEEPER_OFFSET_X - ky, kx + KEEPER_OFFSET_Y, kz)

TRAIN_WINDOWS = {
    0: (0.2, 1.2, 0.4, 1.2, "lefthand"),
    1: (-1.2, -0.2, 0.4, 1.2, "righthand"),
    2: (0.0, 1.0, 1.2, 1.6, "leftjump"),
    3: (-1.0, 0.0, 1.2, 1.6, "rightjump"),
    4: (0.2, 1.2, 0.1, 0.3, "leftstep"),
    5: (-1.2, -0.2, 0.1, 0.3, "rightstep"),
}


def crossing_at_plane(pos, vel, plane_kx=0.0, g=9.81, r=0.11, rest=0.8):
    kx = pos[:, 0].float()
    below = (kx <= plane_kx).nonzero(as_tuple=False).flatten()
    if len(below) > 0:
        i = int(below[0].item())
        if i == 0:
            return float(pos[0, 1].item()), float(pos[0, 2].item()), "interp"
        x0, x1 = kx[i - 1].item(), kx[i].item()
        if abs(x1 - x0) < 1e-9:
            return float(pos[i, 1].item()), float(pos[i, 2].item()), "interp"
        a = (plane_kx - x0) / (x1 - x0)
        ky = pos[i - 1, 1].item() + a * (pos[i, 1].item() - pos[i - 1, 1].item())
        kz = pos[i - 1, 2].item() + a * (pos[i, 2].item() - pos[i - 1, 2].item())
        return float(ky), float(kz), "interp"
    vx = pos[1:, 0].float().mean().item()
    vy = pos[1:, 1].float().mean().item()
    if vx >= -1e-6:
        return float("nan"), float("nan"), "no_flight"
    need = kx[-1].item() - plane_kx
    t_end = need / abs(vx)
    y, z, vz = pos[-1, 1].item(), pos[-1, 2].item(), vel[-1, 2].item()
    t, h = 0.0, 0.005
    while t < t_end - 1e-9:
        s = min(h, t_end - t)
        vz -= g * s
        z += vz * s
        y += vy * s
        if z < r:
            z = r
            vz = -vz * rest
        t += s
    return float(y), float(z), "extrap"


def which_window(ky, kz):
    if ky != ky:
        return None
    for rid, (ymn, ymx, zmn, zmx, _) in TRAIN_WINDOWS.items():
        if ymn <= ky <= ymx and zmn <= kz <= zmx:
            return rid
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=str, default="logs/kicked_balls_53000.pt")
    ap.add_argument("--filtered", type=str, default="logs/kicked_balls_53000_train.pt")
    ap.add_argument("--out", type=str, default="logs/scene_placement_53000.png")
    ap.add_argument("--keeper_plane_kx", type=float, default=0.0)
    args = ap.parse_args()

    raw = torch.load(args.raw, weights_only=False)
    filt = torch.load(args.filtered, weights_only=False)
    r = float(raw.get("ball_radius", 0.11))
    rest = float(raw.get("ground_restitution", 0.8))

    def crossings(data):
        kys, kzs, methods, rids = [], [], [], []
        for t in data["trajectories"]:
            ky, kz, m = crossing_at_plane(t["pos"], t["vel"], args.keeper_plane_kx,
                                         r=r, rest=rest)
            kys.append(ky); kzs.append(kz); methods.append(m)
            rids.append(which_window(ky, kz))
        return kys, kzs, methods, rids

    raw_kys, raw_kzs, _, raw_rids = crossings(raw)
    f_kys, f_kzs, _, f_rids = crossings(filt)

    # --- text summary ---
    print("=== Scene placement summary ===")
    print(f"Kicker   env-local: (0.0, 0.0, 0.76), faces +x (motion -Y)")
    print(f"Keeper   env-local: ({KEEPER_OFFSET_X}, {KEEPER_OFFSET_Y}, ~0.96), yaw +90deg (faces +Y)")
    print(f"Ball aim env-local: ({DESTINATION_CENTER_X}, {DESTINATION_CENTER_Y})")
    print(f"Goal line y = {GOAL_LINE_Y}")
    print(f"Kicker->keeper distance (y): {abs(KEEPER_OFFSET_Y):.1f} m")
    print(f"Keeper sidestep (x): {KEEPER_OFFSET_X} m")
    print()
    print(f"Raw trajectories: {len(raw_kys)}")
    print(f"  reached plane (interp): {sum(1 for k in raw_kys if k==k)}")
    print(f"  in a train window: {sum(1 for rid in raw_rids if rid is not None)}")
    from collections import Counter
    rc = Counter(rid for rid in raw_rids if rid is not None)
    print(f"  per-window: {dict(sorted(rc.items()))}")
    print(f"Filtered trajectories: {len(f_kys)}")
    fc = Counter(rid for rid in f_rids if rid is not None)
    print(f"  per-window: {dict(sorted(fc.items()))}")
    print(f"  named: {[(TRAIN_WINDOWS[k][4], v) for k,v in sorted(fc.items())]}")

    # --- plot ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # (1) keeper-local (ky, kz) crossings + windows
    ax = axes[0]
    for rid, (ymn, ymx, zmn, zmx, name) in TRAIN_WINDOWS.items():
        ax.add_patch(Rectangle((ymn, zmn), ymx - ymn, zmx - zmn,
                               fill=False, lw=1.5,
                               edgecolor=plt.cm.tab10(rid)))
        ax.text((ymn + ymx) / 2, zmx + 0.05, f"{rid}:{name}",
                ha="center", fontsize=7, color=plt.cm.tab10(rid))
    ax.scatter(raw_kys, raw_kzs, s=8, c="lightgray", alpha=0.5, label="raw (all)")
    ax.scatter(f_kys, f_kzs, s=12, c="red", alpha=0.7, label="filtered (in window)")
    ax.set_xlabel("keeper-local ky (lateral, m)")
    ax.set_ylabel("keeper-local kz (height, m)")
    ax.set_title("Crossings at keeper plane (keeper-local)")
    ax.axhline(0.11, color="brown", ls=":", lw=1, label="ground (r=0.11)")
    ax.legend(fontsize=7)
    ax.set_xlim(-2.0, 2.0); ax.set_ylim(-0.2, 2.0)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    # (2) env-local top-down (bx, by)
    ax = axes[1]
    ax.scatter(0, 0, c="blue", s=80, marker="o", label="kicker", zorder=5)
    ax.scatter(KEEPER_OFFSET_X, KEEPER_OFFSET_Y, c="green", s=80, marker="s", label="keeper", zorder=5)
    ax.scatter(DESTINATION_CENTER_X, DESTINATION_CENTER_Y, c="orange", s=60, marker="*", label="ball aim (0,-5)", zorder=5)
    ax.axhline(GOAL_LINE_Y, color="red", ls="--", lw=1, label=f"goal line y={GOAL_LINE_Y}")
    # windows in env-local at keeper plane (kx=0): by=KEEPER_OFFSET_Y, bx=-ky, bz=kz
    for rid, (ymn, ymx, zmn, zmx, name) in TRAIN_WINDOWS.items():
        bx_lo, bx_hi = -ymx, -ymn
        ax.add_patch(Rectangle((bx_lo, KEEPER_OFFSET_Y - 0.0), bx_hi - bx_lo, 0.6,
                               fill=True, alpha=0.25, color=plt.cm.tab10(rid),
                               edgecolor=plt.cm.tab10(rid), lw=1))
        ax.text((bx_lo + bx_hi) / 2, KEEPER_OFFSET_Y - 0.7, f"{rid}:{name}",
                ha="center", fontsize=6, color=plt.cm.tab10(rid), rotation=90)
    # overlay raw crossings in env-local
    raw_bx = [-ky if ky == ky else float("nan") for ky in raw_kys]
    raw_by = [args.keeper_plane_kx + KEEPER_OFFSET_Y] * len(raw_kys)
    ax.scatter(raw_bx, raw_by, c="gray", s=8, alpha=0.5, label="raw crossings @plane")
    f_bx = [-ky for ky in f_kys]
    f_by = [args.keeper_plane_kx + KEEPER_OFFSET_Y] * len(f_kys)
    ax.scatter(f_bx, f_by, c="red", s=14, alpha=0.8, label="filtered crossings")
    ax.set_xlabel("env-local bx (lateral, m)")
    ax.set_ylabel("env-local by (depth, m)")
    ax.set_title("Top-down (env-local)")
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(2.0, -13.0)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)

    # (3) env-local side view at keeper plane (bx, bz)
    ax = axes[2]
    for rid, (ymn, ymx, zmn, zmx, name) in TRAIN_WINDOWS.items():
        bx_lo, bx_hi = -ymx, -ymn
        ax.add_patch(Rectangle((bx_lo, zmn), bx_hi - bx_lo, zmx - zmn,
                               fill=True, alpha=0.2, color=plt.cm.tab10(rid),
                               edgecolor=plt.cm.tab10(rid), lw=1))
        ax.text((bx_lo + bx_hi) / 2, zmx + 0.03, f"{rid}:{name}",
                ha="center", fontsize=6, color=plt.cm.tab10(rid))
    ax.scatter(raw_bx, raw_kzs, c="gray", s=8, alpha=0.5, label="raw crossings")
    ax.scatter(f_bx, f_kzs, c="red", s=14, alpha=0.8, label="filtered crossings")
    ax.axhline(0.11, color="brown", ls=":", lw=1, label="ground")
    ax.axvline(KEEPER_OFFSET_X, color="green", ls="--", lw=1, label=f"keeper x={KEEPER_OFFSET_X}")
    ax.set_xlabel("env-local bx (lateral, m)")
    ax.set_ylabel("env-local bz (height, m)")
    ax.set_title("Side view at keeper plane (env-local)")
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-0.2, 2.0)
    ax.set_aspect("equal")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.out, dpi=130)
    print(f"\n[INFO] saved plot -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
