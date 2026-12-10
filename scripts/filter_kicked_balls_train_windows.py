"""Filter logs/kicked_balls.pt to keep only trajectories that land inside one
of the goalkeeper's TRAIN catch windows at the keeper plane.

Cosoccer-aware version of filter_kicked_balls.py. Recorded trajectories are
already in keeper-local frame (keeper at origin facing +X, ball from +X; see
record_kicked_balls.py). The keeper plane is kx ~ 0 (env-local y =
KEEPER_OFFSET_Y = -11.5). We evaluate each trajectory at kx=0 (interpolate
from the recording if it reached the plane, else extrapolate with projectile
+ one ground bounce using the recorded restitution) and keep it iff (ky, kz)
falls inside one of GOALKEEPER_GOAL_REGIONS["train"].

Window convention matches:
  HumanoidSoccer/source/.../mdp/goal_regions.py  GOALKEEPER_GOAL_REGIONS["train"]
  Humanoid-Goalkeeper/source/.../goalkeeper_env_cfg.py  command_ranges[*]["width"/["height"]
keyed by region id 0..5 (lefthand, righthand, leftjump, rightjump, leftstep,
rightstep).

Example:
  python scripts/filter_kicked_balls_train_windows.py \
    --in logs/kicked_balls.pt --out logs/kicked_balls_train.pt
"""

import argparse
import torch

TRAIN_WINDOWS = {
    0: (0.2, 1.2, 0.4, 1.2),    # lefthand
    1: (-1.2, -0.2, 0.4, 1.2),  # righthand
    2: (0.0, 1.0, 1.2, 1.6),    # leftjump
    3: (-1.0, 0.0, 1.2, 1.6),   # rightjump
    4: (0.2, 1.2, 0.1, 0.3),    # leftstep
    5: (-1.2, -0.2, 0.1, 0.3),  # rightstep
}
EVAL_WINDOWS = {
    0: (0.0, 1.5, 0.3, 1.5), 1: (-1.5, 0.0, 0.3, 1.5),
    2: (0.0, 1.5, 1.2, 1.8), 3: (-1.5, 0.0, 1.2, 1.8),
    4: (0.0, 1.5, 0.1, 0.3), 5: (-1.5, 0.0, 0.1, 0.3),
}
STYLE_NAMES = {0: "lefthand", 1: "righthand", 2: "leftjump",
               3: "rightjump", 4: "leftstep", 5: "rightstep"}


def _eval_at_plane(pos, vel, plane_kx, g=9.81, ball_radius=0.11, restitution=0.8):
    """Return (ky, kz, method) where the ball crosses kx = plane_kx."""
    kx = pos[:, 0].float()
    below = (kx <= plane_kx).nonzero(as_tuple=False).flatten()
    if len(below) > 0:
        i = int(below[0].item())
        if i == 0:
            return float(pos[0, 1].item()), float(pos[0, 2].item()), "interp"
        x0, x1 = kx[i - 1].item(), kx[i].item()
        if abs(x1 - x0) < 1e-9:
            return float(pos[i, 1].item()), float(pos[i, 2].item()), "interp"
        alpha = (plane_kx - x0) / (x1 - x0)
        ky = pos[i - 1, 1].item() + alpha * (pos[i, 1].item() - pos[i - 1, 1].item())
        kz = pos[i - 1, 2].item() + alpha * (pos[i, 2].item() - pos[i - 1, 2].item())
        return float(ky), float(kz), "interp"
    # Extrapolate from last frame.
    vx = pos[1:, 0].float().mean().item()
    vy = pos[1:, 1].float().mean().item()
    if vx >= -1e-6:
        return float("nan"), float("nan"), "no_flight"
    x_last = kx[-1].item()
    need = x_last - plane_kx
    t_end = need / abs(vx)
    y = pos[-1, 1].item()
    z = pos[-1, 2].item()
    vz = vel[-1, 2].item()
    t = 0.0
    h = 0.005
    while t < t_end - 1e-9:
        step = min(h, t_end - t)
        vz -= g * step
        z += vz * step
        y += vy * step
        if z < ball_radius:
            z = ball_radius
            vz = -vz * restitution
        t += step
    return float(y), float(z), "extrap"


def _which_window(ky, kz, windows):
    if ky != ky:  # NaN
        return None
    for rid, (ymn, ymx, zmn, zmx) in windows.items():
        if ymn <= ky <= ymx and zmn <= kz <= zmx:
            return rid
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", type=str, default="logs/kicked_balls.pt")
    parser.add_argument("--out", type=str, default="logs/kicked_balls_train.pt")
    parser.add_argument("--keeper_plane_kx", type=float, default=0.0)
    parser.add_argument("--region_set", type=str, default="train",
                        choices=("train", "eval"))
    args = parser.parse_args()

    data = torch.load(args.inp, weights_only=False)
    trajs = data["trajectories"]
    r = float(data.get("ball_radius", 0.11))
    rest = float(data.get("ground_restitution", 0.8))
    windows = TRAIN_WINDOWS if args.region_set == "train" else EVAL_WINDOWS

    keep_idx, drop_idx = [], []
    rows = []
    region_counts = {}
    method_counts = {"interp": 0, "extrap": 0, "no_flight": 0}
    for i, t in enumerate(trajs):
        ky, kz, method = _eval_at_plane(t["pos"], t["vel"], args.keeper_plane_kx,
                                        ball_radius=r, restitution=rest)
        method_counts[method] = method_counts.get(method, 0) + 1
        rid = _which_window(ky, kz, windows)
        rows.append((i, ky, kz, method, rid, STYLE_NAMES.get(rid, "miss")))
        if rid is not None:
            keep_idx.append(i)
            region_counts[rid] = region_counts.get(rid, 0) + 1
        else:
            drop_idx.append(i)

    kept = [trajs[i] for i in keep_idx]
    out = dict(data)
    out["trajectories"] = kept
    out["num_trajectories"] = len(kept)
    out["filter"] = {
        "source": args.inp, "region_set": args.region_set,
        "keeper_plane_kx": args.keeper_plane_kx,
        "kept_indices": keep_idx, "dropped_indices": drop_idx,
        "n_before": len(trajs), "n_after": len(kept),
        "region_counts": {STYLE_NAMES[k]: v for k, v in sorted(region_counts.items())},
        "method_counts": method_counts,
    }
    torch.save(out, args.out)

    print(f"[INFO] {args.region_set} windows: kept {len(kept)}/{len(trajs)} -> {args.out}")
    print(f"[INFO] region counts: {dict(sorted(region_counts.items()))}")
    print(f"[INFO]   named: {[(STYLE_NAMES[k], v) for k, v in sorted(region_counts.items())]}")
    print(f"[INFO] method counts: {method_counts}")
    if keep_idx:
        kys = torch.tensor([rows[i][1] for i in keep_idx])
        kzs = torch.tensor([rows[i][2] for i in keep_idx])
        print(f"[INFO] kept (ky,kz) at plane: ky[{kys.min():.2f},{kys.max():.2f}] "
              f"kz[{kzs.min():.2f},{kzs.max():.2f}]")


if __name__ == "__main__":
    main()
