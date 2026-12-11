---
name: research-literature
description: Find and check the astrophysics, instrument or rendering literature behind a renderer change, and file what you learn where the next agent will look.
metadata:
  version: 2
---

# Research the literature

1. Look first in `docs/realism_research/`. Notes 01-19 cover LOD, transport, dust, emitters, telescopes, scale and calibration targets. Also check `docs/realism_research/bibliography.md` and `docs/research/BIBLIOGRAPHY.bib`. The answer may already be there. `docs/RENDERER_ARCHITECTURE.md` "Research amendments" is the distilled version, and it overrides older sections.
2. Go to primary sources: the paper (arXiv or DOI), the author's code or data release, or the official instrument documentation. For every number you will use, note the equation, table or figure it comes from.
3. Say what kind of evidence it is: observation, simulation, review or preprint. Say where it stops applying: wavelength range, mass range, redshift, resolution.
4. Turn the claim into something the loop can test, such as "g-r should rise 0.17 mag from face-on to edge-on (Masters 2010)". That becomes a hypothesis for run-experiment.
5. File it:
   - Add the BibTeX entry to `docs/research/BIBLIOGRAPHY.bib`.
   - Add a row to `docs/realism_research/bibliography.md`, or append to the matching numbered note. Start a new numbered note only for a new topic.
   - Commit it with the code change it motivates, or on its own if there is no code change.
   - Keep notes short: claim, source, number, limits.

Never quote a number you have not traced to its source. Note 06's "dual-lobe 0.86/0.14" phase function had no source and had to be withdrawn.
