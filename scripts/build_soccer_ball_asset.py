"""Build a soccer-ball USD that pairs the downloaded visual mesh with a
physics-only analytic sphere, keeping the exact physics of the original
soccer.usda (r=0.11 m, m=0.4 kg, restitution 1.0).

Output: assets/soccer_ball_viz.usda
Run with lab_gk python:
  /home/liujiayi/miniforge3/envs/lab_gk/bin/python scripts/build_soccer_ball_asset.py
"""
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf

REPO = Path(__file__).resolve().parent.parent
USDZ = REPO / "assets" / "soccer_ball.usdz"
OUT = REPO / "assets" / "soccer_ball_viz.usda"

TARGET_RADIUS = 0.11
TARGET_MASS = 0.4

# Measured from USDZ (metersPerUnit=0.01): raw bbox radius 150 stage-units,
# center (0, 150, 0) stage-units. USD does NOT auto-convert metersPerUnit on
# reference, so in this meter-stage those 150 units read as 150 m. Fold the
# 0.01 factor into the scale so the final radius is exactly TARGET_RADIUS.
USDZ_RADIUS_RAW = 150.0
USDZ_CENTER_RAW = Gf.Vec3f(0.0, 150.0, 0.0)

SCALE = TARGET_RADIUS / USDZ_RADIUS_RAW  # ~0.0007333
# The translate op is applied in local (pre-scale) space, so use raw units:
# translating by -USDZ_CENTER_RAW (=-150) then scaling by SCALE recenters to 0.
TRANSLATE = Gf.Vec3f(-USDZ_CENTER_RAW[0],
                    -USDZ_CENTER_RAW[1],
                    -USDZ_CENTER_RAW[2])


def build():
    stage = Usd.Stage.CreateNew(str(OUT))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(stage.GetPseudoRoot())  # will set below

    # Root Xform with rigid body + mass
    ball = UsdGeom.Xform.Define(stage, "/SoccerBall")
    UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(ball.GetPrim())
    mass_api.CreateMassAttr(TARGET_MASS)
    ball.GetPrim().CreateAttribute("physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool, True).Set(True)
    ball.GetPrim().CreateAttribute("physics:kinematicEnabled", Sdf.ValueTypeNames.Bool, False).Set(False)
    ball.GetPrim().CreateAttribute("physics:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(False)

    # Physics collider: analytic sphere (fast, exact, matches training)
    coll = UsdGeom.Sphere.Define(stage, "/SoccerBall/BallCollider")
    coll.CreateRadiusAttr(TARGET_RADIUS)
    UsdPhysics.CollisionAPI.Apply(coll.GetPrim())
    cp = UsdPhysics.CollisionAPI(coll.GetPrim())
    cp.CreateCollisionEnabledAttr(True)
    mat = UsdPhysics.MaterialAPI.Apply(coll.GetPrim())
    mat.CreateRestitutionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.1)
    mat.CreateStaticFrictionAttr(0.1)
    # Hide collider visuals so only the nice mesh shows
    coll.CreatePurposeAttr(UsdGeom.Tokens.guide)

    # Visual mesh: reference the downloaded USDZ, scaled + recentered
    viz = UsdGeom.Xform.Define(stage, "/SoccerBall/VisualMesh")
    viz.GetPrim().GetReferences().AddReference(str(USDZ))
    viz.AddScaleOp().Set(Gf.Vec3f(SCALE, SCALE, SCALE))
    viz.AddTranslateOp().Set(TRANSLATE)

    stage.SetDefaultPrim(ball.GetPrim())
    stage.Save()
    print(f"Wrote {OUT}")
    return stage


def verify():
    stage = Usd.Stage.Open(str(OUT))
    bbf = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], False)
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    for p in stage.Traverse():
        if p.GetTypeName() == "Mesh":
            rng = bbf.ComputeWorldBound(p).ComputeAlignedRange()
            mn = rng.GetMin()
            mx = rng.GetMax()
            for i in range(3):
                mins[i] = min(mins[i], mn[i])
                maxs[i] = max(maxs[i], mx[i])
    cx = [(mins[i] + maxs[i]) / 2 for i in range(3)]
    size = [maxs[i] - mins[i] for i in range(3)]
    radius = max(size) / 2
    print(f"Visual mesh world bbox (m): min={mins} max={maxs}")
    print(f"center={cx} size={size} radius={radius:.4f}")
    print(f"target radius={TARGET_RADIUS}  match={abs(radius - TARGET_RADIUS) < 1e-3}")
    # Check physics schemas
    root = stage.GetPrimAtPath("/SoccerBall")
    print("root apis:", root.GetAppliedSchemas())
    coll = stage.GetPrimAtPath("/SoccerBall/BallCollider")
    print("collider apis:", coll.GetAppliedSchemas(),
          "radius:", coll.GetAttribute("radius").Get())


if __name__ == "__main__":
    build()
    verify()
