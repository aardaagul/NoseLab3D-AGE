# Start here — 3-person hackathon
**State:** Starter only. No real reconstruction, model weights, UI or benchmark delivered yet. Synthetic fixture is deliberately not a head. No feature marked verified.

## Objective
Three mandatory photos (front, right45, left45) → personalized geometry and actual photo texture → interactive 3D nose editor. Preserve original GLB. Six geometric tools, six views, synced before/after and wipe, undo/reset, edit JSON. Aim for <60s but prioritize real quality; first person must finish within 600s per supplied plan. No clinical prediction. Physical mm are estimated unless scale is verified.

## Work streams
| Person | Scope | First step | Read next |
|---|---|---|---|
| Arda | `backend/app`, texture/export/meshqa, integration | T01 contract review then T09 and T06 | docs/plan/04,07,11 |
| Suat | `backend/adapters`, validate/landmarks/cameras/fit/refine/reconstruct | T02/T03/T04 in parallel | docs/plan/03,05,06 |
| Batuhan | `frontend`, deformation, cameras, comparison | T08/T07 using synthetic fixture | docs/plan/08,09 |

## Immediate actions
1. Run `python scripts/doctor.py` and `python -m unittest discover -s tests -v`. Verify actual environment and official rules. No automatic dependency installs in starter.
2. Agree `shared/` contract before implementation. Arda owns changes with both consumers' approval. Initialize Git only if not already initialized; add safe source only. Use separate branches/worktrees, merge small tested commits.
3. Each agent receives only its role prompt in `prompts/`. Use `prompts/LEAD.txt` for first Codex session. Don't have three agents rewrite the same files. Do not paste the whole master plan into chat.
4. CPU multi-view fallback from the beginning; GPU spike timebox ~45–60 min if starting late. At plan G0 (16:50 TRT), use GPU only with actual acceptable evidence; otherwise continue CPU. These are internal targets, not measured results.
5. First real integration target 18:30; 22:00 all musts; overnight robustness; 09:00 rehearsal; 11:30 RC; 12:30 freeze. Preserve rehearsal and delivery buffer. See docs/plan/13 and 14.

## Context budget
Use AGENTS + TASKS + shared contract + one skill + relevant numbered section(s), not all docs. Full original master plan is included unchanged for disputes and details. Read docs/plan/01 for musts and 12 for acceptance before declaring features done. Docs numbered filenames are e.g. `docs/plan/04.md`.

## Data boundary
Keep real data in an explicitly configured local path OUTSIDE this repo and outside agent access. Human-only local runner. `runtime/`, `weights/`, `submission/` are gitignored as defense in depth, not a security sandbox. Don't upload faces to code agents. Synthetic fixture only in repo. Organizer PDF not supplied; the full plan is not official verification.
