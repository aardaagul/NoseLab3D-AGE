---
name: backend-integration
description: Implement local FastAPI job orchestration, validation, adapter integration, artifacts, and error recovery.
---
Read sections 4 and 11. Own backend/app/, scripts/run_local and shared schema with lead approval. Validate required input, image limits and job paths; run one bounded reconstruction worker, explicit progress stages, real errors and safe cleanup. Serve only allowed artifacts on localhost; no personal content in logs; no external requests. Integrate adapter without hidden fallback or fake success. Test job creation/status, invalid input, timeout, missing weights, artifact retrieval, restart and purge. Pin working dependency versions.

For lower context usage, read the numbered sections from `docs/plan/NN.md` rather than loading the full master plan. Follow root AGENTS.md.
