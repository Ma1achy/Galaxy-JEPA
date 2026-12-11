# Replaying the isolated H II wall experiment

Run `python fixture.py` with NumPy and SciPy to regenerate the CPU results.

For the GPU replay, create a separate writable directory containing the scripts in this experiment. Copy each matching source snapshot into a `control/web` and `wall/web` subdirectory, with the Vite files and existing project dependencies available to both. Confirm the control against `control-source.sha256` from the directory containing its `web` folder. The source hash list may include inherited Iteration 16 changes beyond the recorded Git tip. A clean checkout of the recorded tip alone is insufficient.

From the repository root, execute the isolated copy of `stage.py` once. It reads the tracked S1–S6 camera configuration and changes only the copied candidate shaders. Invoke the isolated `run.sh` with Chrome and Playwright available. Run the isolated `compare.py` with the repository on `PYTHONPATH` and Python dependencies available. The PNG sheets and raw planar float32 rasters are generated evidence and stay outside Git. Frame times are hardware-dependent.
