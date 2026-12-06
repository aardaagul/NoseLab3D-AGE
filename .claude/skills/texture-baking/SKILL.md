---
name: texture-baking
description: Bake real input photographs into a coherent UV atlas and export a textured GLB.
---
Read sections 4 and 7. Own backend/pipeline/{texture,export,meshqa}.py. Project actual photos with camera transforms; perform visibility/occlusion tests; blend views with normal-facing and confidence weights, normalize exposure carefully. Preserve eyes, lips, eyebrows and nose details. Mark inferred or unobserved regions. Keep UV seams consistent, source vertex mapping intact, texture embedded in GLB. Test textured roundtrip offline and geometry/UV integrity. Use synthetic images for automated tests; no personal images in logs or agent context.

For lower context usage, read the numbered sections from `docs/plan/NN.md` rather than loading the full master plan. Follow root AGENTS.md.
