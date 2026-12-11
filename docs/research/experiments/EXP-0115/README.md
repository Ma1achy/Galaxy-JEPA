# EXP-0115 · Owner-resolved CPU handoff across zoom and capacity

Diagnostic on a clean source export at
`d631bc2940c8a1af40611be3ca93ebc0e11505b6`. This baseline's packed macro
records differ from the older EXP-0067 GPU fixture. Both are identified
by hash. The two previously diagnosed slots 3364 and 3892 retain their
positions and are linked to actual macro-writer owners in this build.
The model's active macro ancestry must come from those slots, not a
nearest-position classifier. This run has no GPU render, observational
comparison, production modifications or HOLDOUT data.

## Design

From the seed 628 spiral's 1,000 paired young macro slots, include 3364,
3892 and the macro-linked root with the strongest intrinsic F657N
nebular component. The latter is 3418, selected from 219 nonzero
packed nebular components before scheduling. Its packed nebular
fraction is 0.16 and its tabulated F657N nebular term is approximately
3.76 times the F657N continuum term. The original camera is
orthographic, target-centred and at 22° inclination.

Make a 17-pose ascent from 1× to 64× and return along the same poses
(33 frames per root). Compare the untouched scheduler with ownership
tracking off, synchronous ownership enabled, and owner-tracked
cells prefetched by the actual `lod-worker.ts` compiled into a
Node worker thread. The worker shim models the Worker messaging API
and verifies transfer-list identity and post-transfer detachment.
Every active packed primitive and weight must byte-match all
applicable modes, and the active owner prefix must byte-match both
owner-enabled modes. Ascending and descending visits to a given pose
must reproduce the same hashes. The angular profile fade is calculated
separately from current source geometry and the archived raster's
formula. There is no browser timing-budget or GPU tile admission result.

For each source and pose, sum luminosities over retained positive
owned records at the same (w>10^{-6}) projection cutoff used by
the source shader. The owner anchor must point to the exact macro
slot of the parent and every owned active record has the young
point-star archetype. Track arrivals and departures by hashes of the
physical packed records. Then test a natural capacity ramp at 36×
using the original scheduler, persistent buffers, and the same
prefetched and synchronous comparison. The final two capacities
repeat earlier values after growth and shrinkage. No synthetic
records are inserted.

Compute the trial debit (D=min(C,(1-f)B)) where (B) is the
parent continuum-r budget, (C) is the weighted retained scheduled
child continuum-r budget, and (f) is the original nominal parent
fade. Remaining parent and child scales are (1-D/B) and (D/C)
(with zero child scale if (C=0)). Audit their Float32-applied ledger.
For spectral consequences, decode the packed age/metallicity and
separate continuum/nebular terms against the existing production
BandLut compiled for F657N and F814W. Compare a single parent
multiplier against retaining the tabulated nebular term
while debiting only the continuum. Both tests are pre-transfer.

## Evidence

The worker prefetched 1,649 cells and detached all 3,089 transferred
buffers. Worker-assisted CPU generation had zero misses. The
synchronous path had 1,649 cold misses and produced the same
packed and weight arrays. Both ownership-enabled paths agree
exactly, including repeated ascent/descent states and capacity changes.
There were no active owned records targeting a missing macro slot
in these scenes. Orphan fallback outside this fixture remains untested.

| Root | First positive owned record | Owned at zoom 36 / 64 | Largest weighted child Lr fraction of parent | Old family minimum at full cap |
| --- | ---: | ---: | ---: | ---: |
| 3364 | 5× | 3 / 3 | 0.23343% | 6.00204% |
| 3892 | 10× | 1 / 1 | 0.01078% | 6.00000% |
| 3418 | 5× | 1 / 0 | 0.00421% | 6.00000% |

Root 3364 changes identities between 48× and 64× even while the number
of retained children remains three. The nebular donor's one
continuum-only child departs between 48× and 64× on ascent and returns
at 48× on descent. The old parent can already be at 6% by the time
the worker-scheduled replacement first contributes. The proposed
continuum-r ledger stays within 2.94e-8 relative of the original
parent budget across all rows. This is an arithmetic source-budget
closure result, not a test of rendered brightness continuity.

At 36× the current quality-tier cap is 54,000. The natural stress
retains no dynamic primitives through the sampled cap of 1,792.
At 1,856, the target poses retain 151, 184 and 190 total dynamic
records, with 2, 0 and 1 owned positive records respectively.
At 2,048 they retain 495, 886 and 749, with 2, 1 and 1 owned.
At 4,096 all recover the full-cap dynamic prefixes (1,345, 3,064 and
3,090). Capacity rollback to 2,048 and 1,024 is byte-exact. The
reported transitions describe the tested natural scheduler and cap
grid. No unsupported exact transition threshold is inferred.

The scalar parent debit unnecessarily scales the nebular term when
the child pool itself is continuum-only. For this nebular donor's
small available child budget, that removes at most 4.22e-5 of its
intrinsic F657N nebular contribution. The separated policy holds
the tabulated nebular term exactly by construction. In these
three sparse poses, pre-transfer continuum shifts from the
combined child spectra stay below 2.0e-6 relative to their
corresponding unfaded continuum bands. These observations do not
authorise future arbitrary nebular preservation independent of
physical ionising budgets. Transmitted or instrument-dependent
photometry is still unmeasured.

## Next native comparisons

The observed owner onset and departure bracket a practical native
test. Test slot 3418 at 4–5× and 48–64× and slot 3892 at 36× under
the 1,856/1,984 release range identified by this witness. Use a
fresh exact stock A/A baseline on the clean source.  An existing
after-sort emitted-flux witness can compare same-spectrum root
terms, but a nebular-preserving variant needs band-resolved
continuum fractions or independent term accumulation. For a
projected source with the same root profile and transfer on both
terms, the correct local spectral multiplier is
((p F_{mathrm{cont},b}+F_{mathrm{neb},b})/
(F_{mathrm{cont},b}+F_{mathrm{neb},b})).
A copied duplicate F657N channel can independently check the
nebular term while preserving the control F657N channel.
This design still needs native baseline, tile/throughput and
source-anatomy validation.

## Reproduction

With the original Rosse dependencies installed, use a private
clean archive for the web source. From this experiment directory,
with an available repository path:

```sh
mkdir -p clean
git -C "$WORKTREE" archive d631bc2940c8a1af40611be3ca93ebc0e11505b6 web | tar -x -C clean
ln -s "$WORKTREE/web/node_modules" clean/web/node_modules
node witness.mjs > report.json
python plot.py .
```

The script verifies the documented source checksums, deterministic
packed root digest and LUT digest. The worker build is transient.
The preserved report holds each selected record's index, local
identity, weight and source scales along with reproducible
whole-prefix hashes. Node v22.14.0 was used for the measured run.
