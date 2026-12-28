# Reference clips

Recorded footage for offline development. Not committed (see `.gitignore`); keep a backup elsewhere.

Each clip is a video file plus optional sidecars with the same stem:

- `<name>.timestamps.csv`: one capture time in seconds per frame, written by the bring-up recorder.
- `<name>.json`: notes (layout, lighting, exposure settings, camera mode).

Suggested names: `empty_table.mkv`, `rest_layout_01.mkv`, `slow_roll_01.mkv`, `break_01.mkv`, `shot_arm_cue_01.mkv`.

Every video here is picked up by `tests/test_sources.py::test_reference_clip_decodes`. Set `BT_CLIPS_DIR` to use another folder.
