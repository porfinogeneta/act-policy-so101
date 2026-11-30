# SDD ledger — plan: /Users/szymon/Documents/robotics/act/docs/plans/2026-11-29-probe-script-plan.md
Pre-flight: Task 2 consumes Task 1 (assess, load_training, Assessment, Z_MAX_CM); Task 3 consumes REGIONS, load_training. Signatures consistent.
Ruling: not a git repo, so no worktree, no commits, no sdd scripts; ledger kept by hand — no history to recover from — cost: none to results.
Ruling: tests also need probe_logic.region_of(f, s) -> str|None (used by regression test) — added to Task 1 interface — cost: none.
Ruling: in_hull returns False when the hull cannot be built (QhullError, <3 or collinear points) — plan did not say; crash on degenerate training data otherwise — cost: none.
Task 1: complete (tests: pytest test_probe_logic.py -> 7 passed, incl. regression counts 278/294/1148)
Task 2: complete (tests: pytest test_probe.py test_probe_logic.py -> 12 passed; hardware check pending, needs the user at the robot)
Task 3: complete (tests: pytest -> 15 passed; visual check of regions_cam_*.jpg on ep000 frames OK)
Final review: self-review (no independent reviewer dispatched) — hardware parts (probe.py live loop, camera capture) untested without the robot.
Ruling: user dropped purple/orange probing (all positions in them are OOD by construction); probe.py is indist-only, regions kept as a live readout; draw_regions unchanged — cost: none.
Ruling: draw_regions.py and its test removed at the user's request (boundaries will be marked with tape) — cost: none.
