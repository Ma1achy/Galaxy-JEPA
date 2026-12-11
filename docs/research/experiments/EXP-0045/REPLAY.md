# EXP-0045 mixed Gaussian diffuse transport fixture

The snapshot inherits the photometric worktree checkout and its local changes at capture. The source head and modified-file preimage digest are recorded separately. The shader reads two projected records from the normal projector and calculates one central-ray optical integral into an 80-byte readback. The ordinary raster uses its original dispatch and gates.

Replay against the isolated Web snapshot.

```sh
cd web
./node_modules/.bin/vite --host 127.0.0.1 --port 5245 --strictPort
```

From the snapshot root, with Chrome and the repository Python environment available:

```sh
node experiment/capture.mjs http://127.0.0.1:5245/ results.json
python experiment/audit.py results.json audit.json
```

The test runs 28 external and 8 finite pinhole centre-ray cases through a 257×257 viewport. Each uses one diffuse SSP, one absorption-only Gaussian and no photometric overlays, turbulence or scattering. The actual 64-byte packed input words and camera uniforms are archived per case. Both input orders are run independently against a matched clear emitter. The baseline uses the ordinary Mode 2 raster. The analytic comparison reads projected geometry and half-packed opacity, and a separate Python calculation verifies those projection fields from the input words.

The first probe captured an invalid first arm because lazy pipeline compilation awaited after shared fixture uploads. The final fixture initializes the pipeline before any shared uploads. Keep the failed probe separate from the accepted fixture results.

The fixture measures conditional, single-ray, single-pair transmission. It does not measure whole-viewport performance, scattering, multi-cloud transport, continuous angular response, or scientific acceptance.
