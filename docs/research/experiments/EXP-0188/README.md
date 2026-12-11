# EXP-0188 · Official VizieR mirror qualification

The Harvard, IDIA, NAOJ and China-VO routes did not establish a live equivalent for the EXP-0186 Orion Bar query gate. Harvard served one useful search schema, but its VOTable endpoint reported a backend error for every metadata control. No Orion spectral rows or pixels were requested.

## Observed controls

Tests used VizieR’s METAcat and METAtab descriptor tables, which contain catalogue metadata. The tests asked for a single inclusive metadata-key range, a disjoint range union, caps above and at the expected union size, a deliberately truncated union, an empty selection and malformed selectors. Orion requests were restricted to VizieR-3 search forms for the exact product schema and contained no selection/execution parameters. [ASU numeric and output syntax](https://vizier.cfa.harvard.edu/doc/asu.html) · [Official CDS mirror list](https://cds.unistra.fr/)

| Mirror | Metadata-only VOTable controls | Orion search schema |
| --- | --- | --- |
| Harvard | 10 HTTP 200 responses with QUERY_STATUS=ERROR and no TABLE. The database was reported unreachable. | G140H field form displayed Wave, HII-SB and DF3-SB. No current full release projection verified. |
| IDIA | Three sampled metadata requests timed out while waiting for responses. | All four forms timed out. |
| NAOJ | Three sampled connection timeouts over HTTPS. | All four HTTPS form connections timed out. |
| China-VO | Three sampled HTTPS connection errors. | All four HTTPS form connections failed. |

Harvard’s output confirms HTTP success cannot substitute for archive success. The official ASU documentation defines inclusive numeric ranges, disjunction, explicit projection and a maximum per table. It also documents an explicit truncation message, but the live overflow and successful capped responses could not be observed because the backend controls failed. The advertised NAOJ and China-VO URLs use HTTP; the HTTPS probes establish no successful equivalent route. [Output limits and VOTable format](https://vizier.idia.ac.za/vizier/vizHelp/output.htx) · [CDS server status](https://cds.unistra.fr/)

## Decision and replay

The original EXP-0186 unavailability remains in effect. The [candidate mirror contract](proposed-contract.md) preserves the exact approved release, wavelength predicates, projected fields, spectral ordering, all five finite aperture bounds, and the 8-row inventory and four 96-row spectral caps. It must be demonstrated with live metadata success and forced overflow on the same mirror before any new science query. This package does not make a mirror eligible.

Run sh replay.sh GALAXY_JEPA_ROOT EXP0180_PACKAGE_DIR EXP0186_PACKAGE_DIR to verify the unchanged upstream gates and the deterministic metadata result. The optional probe.py commands run only the bundled catalogue-descriptor and schema tests. The package keeps compact field summaries and outcomes with checksums and omits raw HTML.

From the renderer checkout, run `PYTHON=/path/to/python sh docs/research/experiments/EXP-0188/replay.sh "$PWD"` to verify the current repository layout.
