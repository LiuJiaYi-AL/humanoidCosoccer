# Asset Credits

## Soccer ball visual model

- **Model:** "Soccerball" by Hendrick Kganyago (Sketchfab)
- **Source:** https://sketchfab.com/ (downloaded as `.usdz`)
- **License:** CC Attribution 4.0 International (CC BY 4.0)
  https://creativecommons.org/licenses/by/4.0/
- **Modifications:** Wrapped in `assets/soccer_ball_viz.usda` — referenced as
  a visual-only sub-mesh, uniformly scaled to 0.11 m radius and recentered to the
  origin; paired with an analytic physics sphere collider (radius 0.11 m,
  mass 0.4 kg) so simulation physics are unchanged from the original plain ball.

> CC BY requires attribution. Keep this file and the above credit when
> redistributing the project or the `assets/` folder.

## Soccer field visual model

- **Model:** "Soccer Field Lowpoly" (Sketchfab)
- **Source:** https://sketchfab.com/ (downloaded as `.usdz`)
- **License:** TODO — fill in from the Sketchfab model page (likely CC BY)
- **Modifications:** Wrapped in `assets/soccer_field_viz.usda` — referenced as
  a visual-only sub-mesh (no physics), uniformly scaled to ~20 m and recentered
  to the world origin. The physics ground (`GroundPlaneCfg`) is unchanged.

