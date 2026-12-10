"""Diagnostic: print kicker / keeper / ball positions after reset to find why
only one robot is visible per env.

Run:  python scripts/diagnose_scene.py --num_envs 2 --headless
"""

import argparse
import contextlib
import glob
import os
import sys

import gymnasium as gym  # noqa: F401
import torch  # noqa: F401

import isaaclab_tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import setup_preset_cli  # noqa: F401

import goalkeeper.tasks  # noqa: F401


@configclass
class _ScanCfg:
    sim: SimulationCfg = SimulationCfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=2, env_spacing=8.0, replicate_physics=True
    )


def _resolve_motion_files(motion_path: str) -> list[str]:
    if os.path.isdir(motion_path):
        files = sorted(glob.glob(os.path.join(motion_path, "**", "*.npz"), recursive=True))
    else:
        files = sorted(glob.glob(motion_path))
    if not files:
        raise FileNotFoundError(f"No .npz motion files found under: {motion_path}")
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="Isaac-KickVsGoalkeeper-Direct-v0")
    parser.add_argument(
        "--kicker_ckpt",
        type=str,
        default=os.path.expanduser(
            "~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-08-10_07-27-13_style001_stage2_style001_ball/model_18992.pt"
        ),
    )
    parser.add_argument(
        "--keeper_ckpt",
        type=str,
        default=os.path.expanduser("~/Humanoid-Goalkeeper/legged_gym/resources/weight/goalkeeper.pt"),
    )
    parser.add_argument(
        "--motion_path",
        type=str,
        default=os.path.expanduser("~/HumanoidSoccer/motions/soccer-stylized"),
    )
    parser.add_argument("--num_envs", type=int, default=2)
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["kit"])
    args_cli, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args

    scan_cfg = _ScanCfg()
    scan_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        scan_cfg.sim.device = args_cli.device

    with launch_simulation(scan_cfg, args_cli):
        import cosoccer.tasks  # noqa: F401
        from cosoccer.tasks.direct.kick_vs_gk.kick_vs_gk_env_cfg import KickVsGoalkeeperEnvCfg

        env_cfg = KickVsGoalkeeperEnvCfg()
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.action_space = 29
        env_cfg.motion_cfg.motion_files = _resolve_motion_files(args_cli.motion_path)
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device

        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        env.reset(seed=42)

        print("\n========== SCENE DIAGNOSTIC ==========")
        print(f"num_envs = {env.num_envs}")
        print(f"env_origins = {env.scene.env_origins.cpu().tolist()}")

        # Articulations registered in the scene
        print(f"scene.articulations keys = {list(env.scene.articulations.keys())}")
        print(f"scene.rigid_objects keys = {list(env.scene.rigid_objects.keys())}")

        # Kicker
        k = env.kicker
        print("\n--- KICKER ---")
        print(f"  num_instances = {k.num_instances}")
        print(f"  root_pos_w = {k.data.root_pos_w.cpu().tolist()}")
        print(f"  root_quat_w = {k.data.root_quat_w.cpu().tolist()}")

        # Keeper (env.robot)
        r = env.robot
        print("\n--- KEEPER (env.robot) ---")
        print(f"  num_instances = {r.num_instances}")
        print(f"  root_pos_w = {r.data.root_pos_w.cpu().tolist()}")
        print(f"  root_quat_w = {r.data.root_quat_w.cpu().tolist()}")

        # Ball
        b = env.ball
        print("\n--- BALL ---")
        print(f"  num_instances = {b.num_instances}")
        print(f"  root_pos_w = {b.data.root_pos_w.cpu().tolist()}")

        # Per-env x separation
        kx = k.data.root_pos_w[:, 0]
        rx = r.data.root_pos_w[:, 0]
        print("\n--- per-env kicker_x vs keeper_x ---")
        for i in range(env.num_envs):
            print(f"  env {i}: kicker_x={kx[i].item():.3f}  keeper_x={rx[i].item():.3f}  "
                  f"sep={abs(kx[i]-rx[i]).item():.3f}")

        # Inspect the USD stage for visual meshes under each robot prim in env_0.
        print("\n--- USD stage visual-mesh check (env_0) ---")
        try:
            from pxr import Usd, UsdGeom
            stage = env.sim.stage
            for label, prim_path in [("Robot", "/World/envs/env_0/Robot"),
                                     ("Kicker", "/World/envs/env_0/Kicker")]:
                root = stage.GetPrimAtPath(prim_path)
                n_meshes = 0
                n_visible = 0
                if root and root.IsValid():
                    for p in Usd.PrimRange(root):
                        if p.IsA(UsdGeom.Mesh):
                            n_meshes += 1
                            vis = UsdGeom.Imageable(p).ComputeVisibility()
                            if vis != UsdGeom.Tokens.invisible:
                                n_visible += 1
                print(f"  {label} ({prim_path}): valid={bool(root and root.IsValid())} "
                      f"mesh_prims={n_meshes} visible_meshes={n_visible}")

            # Dump the first few levels of the prim tree under each robot.
            print("\n--- prim tree (env_0, depth<=4) ---")
            for label, prim_path in [("Robot", "/World/envs/env_0/Robot"),
                                    ("Kicker", "/World/envs/env_0/Kicker")]:
                root = stage.GetPrimAtPath(prim_path)
                print(f"\n  [{label}] {prim_path}  valid={bool(root and root.IsValid())}")
                if root and root.IsValid():
                    count = 0
                    for p in Usd.PrimRange(root):
                        if count > 60:
                            print("    ... (truncated)")
                            break
                        depth = p.GetPath().pathString.count("/") - prim_path.count("/")
                        if depth > 4:
                            continue
                        has_ref = p.HasAuthoredReferences() or p.HasPayload()
                        print(f"    {'  '*depth}{p.GetName()}  type={p.GetTypeName()} ref={has_ref}")
                        count += 1

            # Compare env_0 vs env_1: do cloned envs have the same visual structure?
            print("\n--- env_0 vs env_1 structure comparison ---")
            for label in ["Robot", "Kicker"]:
                p0 = stage.GetPrimAtPath(f"/World/envs/env_0/{label}")
                p1 = stage.GetPrimAtPath(f"/World/envs/env_1/{label}")
                v0 = bool(p0 and p0.IsValid())
                v1 = bool(p1 and p1.IsValid())
                # Count all descendant prims and those with references (visuals).
                def _count(root):
                    n_total = 0
                    n_ref = 0
                    if root and root.IsValid():
                        for p in Usd.PrimRange(root):
                            n_total += 1
                            if p.HasAuthoredReferences() or p.HasPayload():
                                n_ref += 1
                    return n_total, n_ref
                t0, r0 = _count(p0)
                t1, r1 = _count(p1)
                print(f"  {label}: env_0 valid={v0} total_prims={t0} ref_prims={r0} | "
                      f"env_1 valid={v1} total_prims={t1} ref_prims={r1}")

            # Count prims by typeName (full traversal) to find visual mesh prims.
            print("\n--- prim type histogram (env_0, full traversal) ---")
            for label in ["Robot", "Kicker"]:
                root = stage.GetPrimAtPath(f"/World/envs/env_0/{label}")
                hist = {}
                mesh_paths = []
                if root and root.IsValid():
                    for p in Usd.PrimRange(root):
                        tn = str(p.GetTypeName())
                        hist[tn] = hist.get(tn, 0) + 1
                        if tn == "Mesh" or tn.endswith("Mesh"):
                            mesh_paths.append(p.GetPath().pathString)
                print(f"  [{label}] type histogram: {hist}")
                print(f"  [{label}] mesh-like prims ({len(mesh_paths)}): "
                      f"{mesh_paths[:5]}{'...' if len(mesh_paths)>5 else ''}")

            # Print the reference target (the referenced USD layer) for each robot root.
            print("\n--- reference / payload targets (env_0) ---")
            from pxr import Sdf
            for label in ["Robot", "Kicker"]:
                root = stage.GetPrimAtPath(f"/World/envs/env_0/{label}")
                if not (root and root.IsValid()):
                    print(f"  [{label}] root invalid")
                    continue
                targets = []
                for layer in stage.GetLayerStack():
                    spec = layer.GetPrimAtPath(root.GetPath())
                    if spec and spec.referenceList:
                        for ref in list(spec.referenceList.GetAddedOrExplicitItems()):
                            targets.append(f"{ref.assetPath}|{ref.primPath}")
                    if spec and spec.payloadList:
                        for pl in list(spec.payloadList.GetAddedOrExplicitItems()):
                            targets.append(f"payload:{pl.assetPath}|{pl.primPath}")
                # Also walk a few levels and collect any descendant references.
                desc_targets = []
                for p in Usd.PrimRange(root):
                    if p.HasAuthoredReferences():
                        for layer in stage.GetLayerStack():
                            spec = layer.GetPrimAtPath(p.GetPath())
                            if spec and spec.referenceList:
                                for ref in list(spec.referenceList.GetAddedOrExplicitItems()):
                                    desc_targets.append(f"{p.GetName()}->{ref.assetPath}|{ref.primPath}")
                print(f"  [{label}] root refs ({len(targets)}): {targets[:8]}")
                print(f"  [{label}] descendant refs ({len(desc_targets)}): {desc_targets[:8]}")
        except Exception as e:
            print(f"  stage inspect failed: {e!r}")

        print("\n========== DONE ==========")
        env.close()


if __name__ == "__main__":
    main()
