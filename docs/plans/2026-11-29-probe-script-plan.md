# Probe Script Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A live read-only script that shows where the follower's gripper is relative to the purple and orange regions and says whether the position is a legal test point under the 3 x 3 cm rule, plus a tool that draws the region boundaries on both camera images.

**Architecture:** `probe_logic.py` holds all decisions as pure functions (no hardware, fully tested). `probe.py` is a thin live loop around it (FK from the follower, terminal line, save keys). `draw_regions.py` projects the region boundaries into the camera images with the inverse of `calib.json`.

**Tech Stack:** Python in `~/anaconda3/envs/lerobot/bin/python`, numpy, scipy (Delaunay), pandas, cv2, pytest. FK via `gripper_position.py`.

**Spec:** `/Users/szymon/Documents/robotics/act/probe_design.md`

Not a git repository, so there are no commit steps: "save" means the file is written and the tests pass.

## Global Constraints

- Frame: forward `f = x_cm`, sideways `s = -y_cm`, centimetres, robot base at the origin.
- Purple: sideways -20..-14, forward 5..50. Orange: sideways -4..4, forward 22..34. Edges inclusive.
- Square size 3 x 3 cm, so a position is "square empty" when the Chebyshev distance to every training grip is > 1.5 cm. Constant `SQUARE_CM = 3.0` at the top of `probe_logic.py`.
- Training positions: `dataset_coverage.csv` rows with `x_cm` present, excluding episodes in `held_out_episodes.json` (54 points).
- In-distribution also requires: inside the convex hull of the training grips, outside the orange box and outside the purple box.
- `ON BOUNDARY` when |signed distance to a region edge| <= 0.5 cm (`BOUNDARY_TOL_CM`).
- `probe.py` only reads: use `open_follower`, `read_joints`, `gripper_xyz_cm` from `gripper_position.py`; never `robot.connect()`, never write torque or PID.
- Cameras are referenced by name. Current mapping (from the user, for the evaluation session): `cam_left` = 2, `cam_right` = 1, `cam_gripper` = 0, all 640x480 at 30 fps. Only `cam_left` and `cam_right` are photographed. The indices are constants in `probe.py` (the recording used 0/2, so the old dataset images use a different mapping; names are what matter).
- One record per probe in `probes.json` holds both the position data and the photo paths, so evaluation can read everything for a probe from one place.

## Review Focus

1. Probe exactly on a region edge (e.g. s = -4.0): counts as inside, `ON BOUNDARY` shown.
2. Probe in `purple` mode while outside the purple strip: illegal with reason "outside purple", never a crash.
3. Tip height above 2 cm (arm held in the air): XY is still shown but flagged, because the training grips were measured at the table.
4. Missing or empty `probes.json`, or a corrupted one: the first save creates it, a corrupted one is not overwritten silently.
5. Camera cannot be opened when pressing `p`: report which camera failed, keep the live loop running.

---

### Task 1: Pure probe logic

**Files:**
- Create: `/Users/szymon/Documents/robotics/act/probe_logic.py`
- Test: `/Users/szymon/Documents/robotics/act/test_probe_logic.py`

**Interfaces:**
- Produces:
  - `SQUARE_CM: float = 3.0`, `BOUNDARY_TOL_CM: float = 0.5`, `Z_MAX_CM: float = 2.0`
  - `REGIONS: dict[str, tuple[tuple[float, float], tuple[float, float]]]` = `{"purple": ((-20, -14), (5, 50)), "orange": ((-4, 4), (22, 34))}`, each value `((s_min, s_max), (f_min, f_max))`
  - `load_training(csv_path="dataset_coverage.csv", held_out_path="held_out_episodes.json") -> np.ndarray` of shape (N, 2), columns `(f, s)`
  - `signed_distance(region: str, f: float, s: float) -> tuple[float, str]`: positive inside (distance to the nearest edge), negative outside (distance to the box), and the nearest edge name `"left" | "right" | "near" | "far"` (`left` = smaller s, `near` = smaller f)
  - `nearest_chebyshev(train: np.ndarray, f: float, s: float) -> float`
  - `in_hull(train: np.ndarray, f: float, s: float) -> bool`
  - `@dataclass Assessment`: `legal: bool`, `reasons: list[str]`, `regions: dict[str, tuple[float, str]]` (signed distance and edge for both regions), `on_boundary: list[str]` (region names), `nearest_cheb: float`, `in_hull: bool`
  - `assess(mode: str, train: np.ndarray, f: float, s: float, square: float = SQUARE_CM) -> Assessment` with `mode` in `"purple" | "orange" | "indist"`

- [ ] **Step 1: Write the failing tests** in `test_probe_logic.py`:
  - `test_signed_distance_inside_outside_edge`: orange at (f=28, s=0) gives (4.0, edge) since the nearest edge is s=±4 (distance 4) vs f edges (6): assert 4.0; at (f=28, s=-4) gives 0.0; at (f=28, s=-6) gives -2.0 with edge `"left"`; at (f=40, s=0) gives -6.0 with edge `"far"`.
  - `test_square_empty_uses_chebyshev`: train = [(30, 0)]; probe (30, 1.4) is illegal in `indist`, probe (30, 1.6) passes the square check (assert `nearest_cheb` is 1.6); probe (31.4, 1.4) also fails (Chebyshev, not Euclidean).
  - `test_purple_mode_outside_region_is_illegal`: probe (30, 0) in `purple` mode returns `legal is False` and a reason containing "outside purple".
  - `test_orange_mode_legal_inside_empty_square`: train = [(20, 10)], probe (28, 0) in `orange` mode is legal, `reasons == []`.
  - `test_indist_requires_hull_and_not_in_regions`: with a synthetic square of training points the probe inside the hull with an empty square is legal; a probe outside the hull is illegal with reason "outside the training hull"; a probe inside the orange box is illegal with reason "inside orange".
  - `test_on_boundary_flag`: orange probe at s = -4.3 and s = -3.8 report "orange" in `on_boundary`; s = -3.0 does not.
  - `test_regression_real_counts`: load the real data, count legal positions on the grid `f in arange(5, 50, 0.5)`, `s in arange(-20, 10, 0.5)`, each classified as purple, orange or indist as in the design (orange first, then purple, then in-hull) and assert counts: indist 278, orange 294, purple 1148; `len(load_training()) == 54`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `~/anaconda3/envs/lerobot/bin/python -m pytest test_probe_logic.py -v` in the act folder.
Expected: FAIL with `ModuleNotFoundError: probe_logic`.

- [ ] **Step 3: Implement `probe_logic.py`** with the signatures above. `signed_distance`: inside the box = minimum of the four edge distances; outside = Euclidean distance to the box. `in_hull`: `scipy.spatial.Delaunay(train).find_simplex(...) >= 0` (build once per call is fine; cache with `functools.lru_cache` keyed on `id` is not needed). `assess` fills `regions` for both purple and orange in every mode, adds a reason for each failed condition of the chosen mode, and sets `legal = not reasons`. Training load converts `y_cm` to `s = -y_cm`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `~/anaconda3/envs/lerobot/bin/python -m pytest test_probe_logic.py -v`
Expected: all PASS, including the regression counts 278 / 294 / 1148.

---

### Task 2: Live probe script

**Files:**
- Create: `/Users/szymon/Documents/robotics/act/probe.py`
- Test: `/Users/szymon/Documents/robotics/act/test_probe.py` (formatting and saving only; no hardware)

**Interfaces:**
- Consumes: `probe_logic.assess`, `load_training`, `Assessment`, `Z_MAX_CM`; `gripper_position.open_follower`, `read_joints`, `gripper_xyz_cm`, `make_fk`, `DEFAULT_URDF`.
- Produces:
  - `format_line(mode: str, xyz_cm: np.ndarray, a: Assessment) -> str`: one line with f, s, z, for each region its state (`inside`/`outside`), signed distance and nearest edge, `ON BOUNDARY` markers, nearest training distance (Chebyshev), and `LEGAL` or `NOT LEGAL: <reasons>` for the chosen mode; ` | TIP HIGH z=..` appended when z > `Z_MAX_CM`.
  - `append_probe(path: str, record: dict) -> int` returns the probe id; creates the file (JSON list) when missing, raises `ValueError` if the existing file is not a JSON list (does not overwrite).
  - `capture_photos(probe_id: int, out_dir: str, cameras: dict[str, int]) -> dict[str, str]` saves `probe_<id>_<camname>.jpg` for each camera and returns paths, with `None` for a camera that failed to open (and a printed message naming it).
  - `attach_photos(path: str, probe_id: int, photos: dict[str, str | None]) -> None` writes the photo paths into the `photos` field of that probe's record in `probes.json` (the record is created by `append_probe` with `photos: {}`); raises `KeyError` for an unknown id.
  - Record fields: `id`, `mode`, `joints`, `f`, `s`, `z`, `legal`, `reasons`, `nearest_cheb`, `regions`, `timestamp`, `photos` (`{"cam_left": path|null, "cam_right": path|null}`).
  - Workflow: with the arm over the marker position press `s` (saves the pose), move the arm away and place the marker, then press `p` (photographs the marker from both cameras and attaches the photos to the last saved probe). Pressing `p` again replaces the photos.
  - CLI: `probe.py {purple,orange,indist} [--port] [--probes probes.json] [--photos-dir probe_photos]`.

- [ ] **Step 1: Write the failing tests** in `test_probe.py`:
  - `test_format_line_legal_and_not_legal`: a legal orange probe's line contains `LEGAL` and not `NOT LEGAL`; an illegal one contains `NOT LEGAL` and the reason text.
  - `test_format_line_tip_high`: z = 3.5 appends `TIP HIGH`; z = 0.5 does not.
  - `test_append_probe_creates_and_increments`: first call on a missing path returns 0 and creates the file, the second returns 1 and the file holds two records.
  - `test_append_probe_refuses_corrupt_file`: a file containing `{"a": 1}` raises `ValueError` and is unchanged.
  - `test_attach_photos_updates_record`: after `append_probe` returns id 0, `attach_photos(path, 0, {"cam_left": "a.jpg", "cam_right": None})` makes the file's record 0 hold exactly those paths and leaves its position fields unchanged; `attach_photos(path, 7, {...})` raises `KeyError`.

- [ ] **Step 2: Run to verify they fail**

Run: `~/anaconda3/envs/lerobot/bin/python -m pytest test_probe.py -v`
Expected: FAIL with `ModuleNotFoundError: probe`.

- [ ] **Step 3: Implement `probe.py`.** Main loop at about 5 Hz: `read_joints` then `gripper_xyz_cm`, convert to `(f, s) = (x, -y)`, `assess`, print `format_line` with carriage-return overwrite. Keys read without Enter via `termios`/`select`: `s` appends a record (`mode`, `joints`, `f`, `s`, `z`, `legal`, `reasons`, `nearest_cheb`, `regions`, timestamp) and prints the id, even when not legal (the `legal` field records it); `p` calls `capture_photos` then `attach_photos` for the last saved id (message if none saved yet); `q` or Ctrl+C exits and calls `robot.bus.disconnect(disable_torque=False)`. Camera indices are constants `CAMERAS = {"cam_left": 2, "cam_right": 1}` with a comment that `cam_gripper` is 0 and that the dataset was recorded with a different mapping.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `~/anaconda3/envs/lerobot/bin/python -m pytest test_probe.py test_probe_logic.py -v`
Expected: all PASS.

- [ ] **Step 5: Hardware check with you at the robot.** Run `~/anaconda3/envs/lerobot/bin/python probe.py orange`, move the gripper across the orange box edges. Expected: the signed distance for orange changes sign as you cross an edge, `ON BOUNDARY` appears within 0.5 cm of it, and the line shows `NOT LEGAL` when you stand within 1.5 cm of a training position. Repeat with `purple`. Press `s`, then `p`, and check `probes.json` and `probe_photos/`.

---

### Task 3: Draw the regions on the camera images

**Files:**
- Create: `/Users/szymon/Documents/robotics/act/draw_regions.py`
- Test: `/Users/szymon/Documents/robotics/act/test_draw_regions.py`

**Interfaces:**
- Consumes: `probe_logic.REGIONS`, `load_training`; `calib.json` (`calib[cam]["H"]` maps pixel `(u, v, 1)` to base-frame `(x, y, 1)` in cm, x forward, y left).
- Produces:
  - `project(H: np.ndarray, f: float, s: float) -> tuple[float, float]`: base-frame point to pixel `(u, v)` using `np.linalg.inv(H)`, with `x = f`, `y = -s`.
  - `region_polygon(region: str, step_cm: float = 1.0) -> list[tuple[float, float]]`: the box boundary as `(f, s)` points sampled every `step_cm`, closed.
  - CLI: `draw_regions.py [--calib calib.json] [--image-left PATH --image-right PATH | --live] [--out-dir .]` writes `regions_cam_left.jpg` and `regions_cam_right.jpg` with purple and orange outlines and the training grips as small dots. `--live` grabs a frame from each named camera using the `CAMERAS` indices from `probe.py` (`cam_left` = 2, `cam_right` = 1).

- [ ] **Step 1: Write the failing tests** in `test_draw_regions.py`:
  - `test_project_round_trip`: for the real `calib.json` and `cam_right`, mapping a pixel through `H` to `(x, y)` and then `project(H, f=x, s=-y)` returns that pixel within 1e-6.
  - `test_region_polygon_is_closed_and_on_boundary`: the first and last point are equal; every point has `signed_distance == 0` (within 1e-9) for its region.

- [ ] **Step 2: Run to verify they fail**

Run: `~/anaconda3/envs/lerobot/bin/python -m pytest test_draw_regions.py -v`
Expected: FAIL with `ModuleNotFoundError: draw_regions`.

- [ ] **Step 3: Implement `draw_regions.py`** with the signatures above. Outlines: purple `(208, 63, 122)` in BGR order matching the plot colours, orange `(12, 137, 232)`; a caption on each image stating "approximate, +-1-2 cm; the left camera has moved".

- [ ] **Step 4: Run all tests to verify they pass**

Run: `~/anaconda3/envs/lerobot/bin/python -m pytest -v` in the act folder.
Expected: all PASS.

- [ ] **Step 5: Visual check.** Run `draw_regions.py --image-left camera_photos/camera_0.jpg --image-right camera_photos/camera_2.jpg` (or `--live`) and look at the two output images: the purple strip should lie on the left of the table and the orange box in the middle; the training dots should sit where the pen starts in `overlay_both.jpg`. Write down how far off the outlines are, and put tape at the boundary corners using `probe.py` if the offset is larger than about 2 cm.

---

## Self-Review

- **Spec coverage:** live region detection with signed distance and boundary flag (Task 1, 2); 3 x 3 rule in all three modes (Task 1); in-distribution hull and region exclusions (Task 1); save key with pose and photo key (Task 2); boundary drawn on both cameras (Task 3); read-only and camera-name constraints (Global Constraints, Task 2); tape fallback (Task 3 step 5). Arm replay, footprint tests, and drift correction are non-goals in the design.
- **Types:** `(f, s)` order is used throughout; `signed_distance` returns `(float, str)` in both `Assessment.regions` and `probe.format_line`; `REGIONS` value layout is `((s_min, s_max), (f_min, f_max))` everywhere.
- **Review Focus:** items 1 and 2 are pinned by Task 1 tests; item 3 by `test_format_line_tip_high`; item 4 by `test_append_probe_refuses_corrupt_file`; item 5 is handled in `capture_photos` and checked in the hardware step.
- **Proportion:** three tasks, about 10 tests, interfaces and test assertions only; bodies are left to the implementer.
