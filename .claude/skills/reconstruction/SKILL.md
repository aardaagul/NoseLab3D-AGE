---
name: reconstruction
description: Three-view facial geometry, camera fitting, and person-specific nose reconstruction for the local hackathon pipeline.
---
Read master plan sections 3–6. Own backend/pipeline/{validate,landmarks,cameras,fit,refine,reconstruct}.py and backend/adapters/. Inventory hardware and licenses; implement a short GPU spike and CPU multiview alternative. Use three views jointly with shared identity and per-view cameras; model head rotation, not static world assumptions. Refine the nose with robust reprojection and smooth regularization. Return MeshBundle in agreed coordinates, report uncovered regions and nominal scale honestly. Use synthetic fixtures in agent context; humans run consented data locally. Test finite mesh, correct pose and actual different geometry for different inputs. No generic face masquerading as personalized. Report run times, limitations and fallback decision.

For lower context usage, read the numbered sections from `docs/plan/NN.md` rather than loading the full master plan. Follow root AGENTS.md.
