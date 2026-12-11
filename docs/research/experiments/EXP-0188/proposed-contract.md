# EXP-0188 · Candidate mirror contract

This is a metadata-only proposal. It does not authorize requests for astrophysical rows. It applies only to a documented official VizieR mirror carrying J/A+A/685/A74 when live controls establish the equivalent checks below. Preserve the EXP-0180 parent and all five EXP-0186 aperture bounds. Recheck both original manifests before considering data access.

## Selector translation

Translate the fixed EXP-0186 ADQL ranges to ASU Wave constraints with the documented inclusive A..B syntax and the pipe disjunction for the four inventory ranges. URL-encode the pipes and the literal plus sign in A+A. Request one exact subtable at a time. Keep the original field order, do not use broadened catalogue-only selectors or appended computed columns, and set the original limits with -out.max. For spectra use the original ascending Wave order. See [official ASU qualification syntax](https://vizier.cfa.harvard.edu/doc/asu.html#Annex) and [mirror output conventions](https://vizier.idia.ac.za/vizier/vizHelp/output.htx).

## Live qualification runs

- Test a single range with known metadata keys, then a disjoint range union. Verify both inclusive endpoints, exclusion of the gap, field projection and deterministic order. Use catalog-descriptor METAtab keys or another metadata-only auxiliary table. Testing a failed database is not a test of predicate semantics.
- Repeat that same union above, exactly at and below its observed total. Require explicit truncation on the below-total cap and no truncation marker on successful controls. Verify the transmitted rows actually obey the cap. A document with the cap-sized maximum is acceptable only if completeness has independent positive evidence from the same service contract. The documentation says the cap is per table, so each science response would be required to contain exactly one selected table.
- Verify live no-match, invalid predicate and invalid requested-output behavior. An HTTP 200 response with an Error or a QUERY_STATUS other than OK must be rejected regardless of rows. A successful-looking response with missing columns, wrong table, out-of-predicate values or unknown status is also rejected. In ASU successful responses lacking a positive status, an independently verified exact count for identical selectors plus validated metadata and wire format would be necessary before proposing replacement of the original positive-status rule. No such exception is verified here.
- Resolve the full exact Orion subtable and release identity in current mirror metadata. Verify selection field units, product names, wavelength frame, projection order and per-table maximum. Cached search forms can support schema identification only. They do not prove query equivalence or current snapshot provenance.
- Use HTTPS with no redirects and an allowlisted host and endpoint. Require valid VOTable, one expected resource/table, bounded bytes, all status elements checked including after the table, allowed fields only, local inclusive wavelength validation and an independent audit of all physical line identifiers. Do not rely on local trimming to correct an overbroad archive request.
- Freeze and verify a separate manifest of the observed successful controls, exact equivalent queries, service identity, gate outputs and parser implementation before any new science access.

The proposed mirror would preserve the original 8-row inventory cap and the four separate 96-row spectrum caps. The original EXP-0186 scientific thresholds remain independent of the access route.
