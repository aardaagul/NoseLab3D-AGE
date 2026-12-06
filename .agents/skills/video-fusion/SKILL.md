---
name: video-fusion
description: Select additional local video frames and genuinely fuse them into multiview reconstruction or UV texture.
---
Read sections 5–7 and 10. Activate only after P0 stable. Own backend/pipeline/video.py. Decode 5–10 s video locally, select sharp diverse-yaw frames, deduplicate and keep required photos. Pose/quality-check frames, cap count and budget, feed real additional observations to fitting or UV pipeline. Compare with/without video on allowed data, report actual contribution and latency. Do not award bonus to mere video upload. Recover to photo-only pipeline on invalid video; never mislabel video usage.

For lower context usage, read the numbered sections from `docs/plan/NN.md` rather than loading the full master plan. Follow root AGENTS.md.
