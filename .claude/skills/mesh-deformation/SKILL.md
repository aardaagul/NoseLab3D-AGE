---
name: mesh-deformation
description: Implement six real regional rhinoplasty mesh controls with smooth masks, units, and deterministic undo.
---
Read section 8. Own frontend/src/three/{deform,masks}.ts and geometry tests. Immutable baseline; semantic landmark masks tied to topology hash; smooth falloff; correct mm/metre and degree conversion, symmetric width delta/2 per side, stable rotation pivot. Preserve UV seams, recompute normals and bounds. Validate zero identity, numerical control points, outside-ROI unchanged, combinations, reset and undo. Reject or clamp invalid geometry with visible applied value. Never claim clinical accuracy or physical calibration without evidence.

For lower context usage, read the numbered sections from `docs/plan/NN.md` rather than loading the full master plan. Follow root AGENTS.md.
