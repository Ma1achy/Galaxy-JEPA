---
name: critique-render
description: Look at renders beside matched real galaxies and name what gives them away - where, what, and the likely cause in the code.
metadata:
  version: 2
---

# Critique a render

1. Make the sheet: `uv run python tools/realism_loop/loop.py contact-sheet <batch>`. Each tile is render (left) and its own target real (right), both forward-modelled to SDSS 0.396"/px and shown through the visual judge's one stretch. Open `<batch>/contact_sheet.png` and look at it at full size.
2. Compare like with like: same angular scale, same seeing, same stretch. Never judge a render against a real at a different scale or through a different display path.
3. For each tell, write one line: **location** (core, arms, outer disc, field, whole stamp), **feature** (too blue, too compact, missing dust lanes, no field stars, ringing, too smooth), and **likely cause** (file or parameter in `web/src`, or the forward model in `tools/realism_loop/forward_model.py`).
4. Rank tells by how many tiles show them. The tell on most tiles is the next hypothesis.
5. Check a tell is not a real-side artefact: reals can carry trails, ghosts, frame edges. `tools/realism_loop/reference_qa.py` already drops single-band glitches; frame-edge padding is dropped by `visual_judge.drop_padded`.
6. Turn a recurring tell into a number when you can (colour, r50, field-star count) so `loop.py score` can track it.

Known tells today (2026-12-11): renders too compact and too blue; field content far too faint and sparse against SDSS reals; every render at PA 0.

Keep it short. A critique is a list of tells, not a report.
