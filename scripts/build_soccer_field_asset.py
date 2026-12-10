"""Build a VISUAL-ONLY soccer-field USD asset from the downloaded stadium model.

No physics schemas are added: the field is pure decoration. The existing
GroundPlaneCfg in the env config keeps providing the physics ground, so ball/
robot dynamics are unchanged.

Output: assets/soccer_field_viz.usda
Run with lab_gk python:
  /home/liujiayi/miniforge3/envs/lab_gk/bin/python scripts/build_soccer_field_asset.py

Tune scale/offset by editing FIELD_SCALE_M / FIELD_OFFSET_M below, then rerun.
"""
from pathlib import Path
from pxr import Usd, UsdGeom, Gf

REPO = Path(__file__).resolve().parent.parent
USDZ = REPO / "assets" / "soccer_field.usdz"
OUT = REPO / "assets" / "soccer_field_viz.usda"

# Measured from the USDZ (metersPerUnit=0.01, raw stage units):
#   bbox size (8422, 300, 14233), center (-966, 147, 2135)
# USD does not auto-convert metersPerUnit across references, so raw units land
# as meters in this meter-stage. FIELD_SCALE_M is the desired field LENGTH along
# the model's long axis (Z) in meters; the other axes scale uniformly.
FIELD_SIZE_RAW = Gf.Vec3f(8422.0, 300.0, 14233.0)
FIELD_CENTER_RAW = Gf.Vec3f(-966.4, 147.0, 2135.6)

# --- tunable knobs (edit + rerun) ---
# Desired long-axis length in meters. 20 m ~ one env_spacing cell.
FIELD_LENGTH_M = 55.0
SCALE = FIELD_LENGTH_M / FIELD_SIZE_RAW[2]  # uniform
# Where the field center should sit in the env, in meters (env-local).
# (0,0,0) centers it on the kicker; tune to push a goal onto the keeper at y=-5.
# Z lifts the field so the grass (bbox bottom, thickness 0.42 m) sits at/above
# the physics ground plane (Z=0) instead of sinking below it. 0.21 = half the
# field thickness; add a hair more to avoid z-fighting with GroundPlaneCfg.
FIELD_OFFSET_M = Gf.Vec3f(-9.0, 18.5, 0.6)
# --- end knobs ---


def build():
    stage = Usd.Stage.CreateNew(str(OUT))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    field = UsdGeom.Xform.Define(stage, "/Field")
    viz = UsdGeom.Xform.Define(stage, "/Field/FieldMesh")
    viz.GetPrim().GetReferences().AddReference(str(USDZ))
    # The USDZ is Y-up (thin axis = Y = up), but Isaac Sim world is Z-up. Add
    # rotateX(+90) to map field +Y -> world +Z so the pitch lies flat.
    # xformOpOrder = [rotateX, scale, translate] => translate innermost (local),
    # so recenter with raw units like the ball script.
    viz.AddRotateXOp().Set(90.0)
    viz.AddScaleOp().Set(Gf.Vec3f(SCALE, SCALE, SCALE))
    viz.AddTranslateOp().Set(-FIELD_CENTER_RAW)

    # Parent offset (meters, env-local)
    field.AddTranslateOp().Set(FIELD_OFFSET_M)

    stage.SetDefaultPrim(field.GetPrim())
    stage.Save()
    print(f"Wrote {OUT}  (scale={SCALE:.6f}, offset={FIELD_OFFSET_M})")
    return stage


def verify():
    stage = Usd.Stage.Open(str(OUT))
    bbf = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], False)
    mins = [1e9, 1e9, 1e9]; maxs = [-1e9, -1e9, -1e9]
    has_collision = False
    for p in stage.Traverse():
        if p.GetTypeName() == "Mesh":
            rng = bbf.ComputeWorldBound(p).ComputeAlignedRange()
            mn = rng.GetMin(); mx = rng.GetMax()
            for i in range(3):
                mins[i] = min(mins[i], mn[i]); maxs[i] = max(maxs[i], mx[i])
            if p.HasAPI("PhysicsCollisionAPI") or p.HasAPI("PhysicsRigidBodyAPI"):
                has_collision = True
    sz = [maxs[i] - mins[i] for i in range(3)]
    cx = [(mins[i] + maxs[i]) / 2 for i in range(3)]
    print(f"Field world bbox (m): min={mins} max={maxs}")
    print(f"center={cx} size={sz}")
    print(f"any physics/collision schemas on meshes: {has_collision}  (must be False)")


if __name__ == "__main__":
    build()
    verify()
