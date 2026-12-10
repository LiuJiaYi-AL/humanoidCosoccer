"""Filter ``logs/kicked_balls.pt`` to keep only saveable trajectories.

A trajectory is kept iff, extrapolated to ``--target_distance`` m of horizontal
flight (the new keeper plane), the ball lands within a saveable envelope:
``abs(ky) <= --max_ky`` and ``kz in [--min_kz, --max_kz]``.

The recorded dataset was captured with the keeper at ~6.5 m, so each trajectory
only covers 0-6.5 m of flight. We extrapolate each one forward to the target
distance using projectile motion (gravity + a single ground bounce with the
recorded restitution) and evaluate the envelope at that point.

Example:
  python scripts/filter_kicked_balls.py \
    --in logs/kicked_balls.pt \
    --out logs/kicked_balls_filtered.pt \
    --target_distance 11.7 --max_ky 1.5 --min_kz 0.3 --max_kz 2.2
"""

import argparse
import torch


def _extrapolate_to_distance(pos: torch.Tensor, vel: torch.Tensor, target_distance: float,
                             g: float = 9.81, ball_radius: float = 0.11,
                             restitution: float = 0.8) -> tuple[float, float]:
    """Return (ky, kz) where the ball has flown ``target_distance`` m horizontally.

    ``pos``/``vel`` are in keeper-local frame: kx decreases as the ball approaches
    the keeper. Horizontal velocity is taken as constant (the sim has no air
    drag); vertical motion is projectile + one ground bounce.
    """
    # Constant horizontal velocity from post-kick frames (frame 0 holds the
    # pre-impact velocity, so skip it).
    vx = pos[1:, 0].float().mean().item()
    vy = pos[1:, 1].float().mean().item()

    # Integrate from the last recorded frame.
    x_last = pos[-1, 0].item()
    y_last = pos[-1, 1].item()
    z_last = pos[-1, 2].item()
    vz_last = vel[-1, 2].item()

    traveled_last = pos[0, 0].item() - x_last  # already flown at last frame
    need = target_distance - traveled_last
    if need <= 0.0:
        # Already past the target within the recording.
        return y_last, z_last

    t_end = need / abs(vx)
    t = 0.0
    z = z_last
    vz = vz_last
    y = y_last
    h = 0.005  # sub-step (s)
    while t < t_end - 1e-9:
        step = min(h, t_end - t)
        vz -= g * step
        z += vz * step
        y += vy * step
        if z < ball_radius:
            z = ball_radius
            vz = -vz * restitution
        t += step
    return y, z


def main():
    parser = argparse.ArgumentParser(description="Filter kicked-ball trajectories by saveable envelope.")
    parser.add_argument("--in", dest="inp", type=str, default="logs/kicked_balls.pt")
    parser.add_argument("--out", type=str, default="logs/kicked_balls_filtered.pt")
    parser.add_argument("--target_distance", type=float, default=11.7,
                        help="Horizontal flight distance (m) at which to evaluate the envelope.")
    parser.add_argument("--max_ky", type=float, default=1.5,
                        help="Keep trajectories with abs(ky) <= this at the target distance.")
    parser.add_argument("--min_kz", type=float, default=0.3)
    parser.add_argument("--max_kz", type=float, default=2.2)
    args = parser.parse_args()

    data = torch.load(args.inp, weights_only=False)
    trajs = data["trajectories"]
    g = 9.81
    r = float(data.get("ball_radius", 0.11))
    rest = float(data.get("ground_restitution", 0.8))

    keep_idx: list[int] = []
    drop_idx: list[int] = []
    kept_rows: list[tuple[int, float, float]] = []
    for i, t in enumerate(trajs):
        ky, kz = _extrapolate_to_distance(t["pos"], t["vel"], args.target_distance,
                                          g=g, ball_radius=r, restitution=rest)
        ok = (abs(ky) <= args.max_ky) and (args.min_kz <= kz <= args.max_kz)
        if ok:
            keep_idx.append(i)
            kept_rows.append((i, ky, kz))
        else:
            drop_idx.append(i)

    kept = [trajs[i] for i in keep_idx]
    out = dict(data)
    out["trajectories"] = kept
    out["num_trajectories"] = len(kept)
    out["filter"] = {
        "source": args.inp,
        "target_distance": args.target_distance,
        "max_ky": args.max_ky,
        "min_kz": args.min_kz,
        "max_kz": args.max_kz,
        "kept_indices": keep_idx,
        "dropped_indices": drop_idx,
        "n_before": len(trajs),
        "n_after": len(kept),
    }
    torch.save(out, args.out)

    # Stats.
    if kept_rows:
        kys = torch.tensor([r[1] for r in kept_rows])
        kzs = torch.tensor([r[2] for r in kept_rows])
        print(f"[INFO] kept {len(kept)}/{len(trajs)} trajectories -> {args.out}")
        print(f"[INFO] dropped {len(drop_idx)}: {drop_idx}")
        print(f"[INFO] kept ky range: [{kys.min():.3f}, {kys.max():.3f}]  "
              f"kz range: [{kzs.min():.3f}, {kzs.max():.3f}]")
    else:
        print("[WARN] no trajectories kept; check the envelope thresholds.")


if __name__ == "__main__":
    main()
