---
name: critique-render
description: Inspect Galaxy Splat renders and verified DEV references directly, identify visual differences at matched scales and turn recurring tells into quantitative checks.
metadata:
  version: 1
---

# Critique render

1. Identify the question, mode, checkpoint and feature. Obtain the render and same-condition real DEV reference, along with label, pose, filter, distance or scale and provenance. Refer to the [fixed camera configuration](../../../configs/realism_checkpoints_s1_s6.json) and [DEV staging tool](../../../tools/realism_loop/stage_iteration_critique.py). Verify the split through the approved manifest and harness before opening reference images. Keep any request for milestone scoring in the [frozen evaluator](../../../tools/realism_loop/blind_judge_harness.py).
2. Open each actual image or frame sequence with an image viewer. Read linear arrays when needed to validate shape, channel order, nonempty output, masks or photometry. Record exactly which requested images or views were inspected and state when pixels were unavailable. Treat thumbnail loss, blank captures, invalid maps, wrong modes and mismatched scales as evidence problems to reproduce before grading a feature.
3. In Mode A, inspect native detail, structure across views, temporal continuity and physically justified optics at the requested scale. In Mode B, verify a matching instrument, bandpass, field, sampling, PSF and canonical display before attributing differences to morphology. Use paired native crops and calibrated arrays when relevant. Keep qualitative unmatched PSF, WCS, coverage or RGB comparisons labelled as such. Use the [forward model](../../../tools/realism_loop/forward_model.py) and [detail metrics](../../../tools/realism_loop/mode_a_detail_metrics.py).
4. Report differences by frame and location, appearance, severity from 1 to 5, recurrence and plausible cause. Record competing causes and the measurement or ablation that would distinguish them. For example, map a repeated point-source ring to an encircled-energy or radial-colour test and a disappearing dust lane to matched-band attenuation across distinct views. Use controlled region and band measurements to check high-impact visual findings.
5. Keep labelled comparisons and qualitative criticism separate from a fresh DEV feedback judge's blind inputs. Stage blind material only through the [harness](../../../tools/realism_loop/blind_judge_harness.py) with its unchanged prompt and packaging. Record recurring verified tells and inconclusive findings in the assigned experiment record. [Methods and review records](../../../docs/research/METHODOLOGY.md#execution-and-independent-review)
