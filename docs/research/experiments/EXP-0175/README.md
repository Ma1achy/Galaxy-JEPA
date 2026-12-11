# EXP-0175 · Isolated full-bar diffuse covariance candidate

**Decision:** mechanically verified hypothesis. Optical, visual, performance and scientific acceptance are pending. No GPU or protected observations were used.

The private candidate rotates the planar major axis of a thin diffuse stellar Gaussian toward the local radial continuation of the clamped full-bar arm. It uses the existing arm density response for the inner transition and drops to zero across the last 0.04 disk scale lengths before the tip. The earliest centreline response was active at 1.06758 disk scale lengths with ridge 0.00067–0.00101. Candidate weight remained zero there and across the inner neighbourhood. First nonzero centreline rotation occurred at 1.08402–1.08900. At the 1.225383 tip and beyond, weight is exactly zero and approaches zero with vanishing slope from the interior. The candidate preserves the arm geometry and density. The full-bar weight, low flocculent response and inactive-ram requirements exclude other mechanisms from this experiment.

| Packed fixture | Rotated records | Total root records | Median axial rotation |
| --- | ---: | ---: | ---: |
| Barred seed 7 | 56 | 9,543 | 23.93° |
| Barred seed 628 | 40 | 9,543 | 31.87° |
| Barred seed 941 | 35 | 9,543 | 31.93° |
| Barred seed 7, reverse winding | 41 | 9,543 | 39.29° |

Three nominal spiral seeds, explicit weak and zero bar, full bar with an irregular disc, and full bar with active ram pressure remain exact. All 11 cases use exactly repeatable stock, disabled and candidate generation. The branch changes only quaternion words within the listed records. In-plane rotation can change the sign of an IEEE zero in the other quaternion coordinates, which remain numerically zero. All centres, population labels, identities, sigma eigenvalues, amplitudes, ages, metallicities, optical coefficients, residual buffers, structural contexts and donor ledgers compare exactly. Maximum squared quaternion norm error is 7.26e-8. Maximum axis difference from a calculation using the already-rounded packed source position is 2.45e-6 rad. The covariance eigenvalues are preserved. Orientation may still modify native cutoffs, visibility and ray transport.

In every fixture the base catalogue has 24,000 records with exact bytes. Three interior fly steps have 856–2,814 dynamic records per fixture and pose. The replay verifies their exact packed bytes, weights, source owners, cache keys, and debug scheduling state. The 51 archived compiler inputs were compared byte for byte with Git 3f2a2d7. TypeScript and the full Vite production build completed, and 61 existing unit tests passed on the private patched tree. The standard Vite bundle-size notice remains.

## Reproduction

The complete [replay archive](replay.tar.gz) has SHA-256 `2aba21b0c7a4eb71d4b545b4051c33f302fc3a64aa2e847c1e3545cfff386217`.

The verified stock sources are the 51-file EXP-0174 subset. The full web tree at 3f2a2d7 also supplies them. Place a copy of the stock web contents in off/web and candidate/web next to these scripts. Check the source hashes using shasum -a 256 -c from the stock repository root. Then stage and replay from the extracted EXP-0175 directory.

```sh
python3 stage.py /path/to/stock
node verify.mjs /path/to/stock/web off/web candidate/web /path/to/web-with-node-modules > verify.json
```

The last argument supplies the compatible esbuild installation from the project. The existing local Node version was 22.14.0. The candidate.diff and off.diff patches can also be applied directly in separate pristine full Git snapshots at that revision. The candidate build is enabled only in the isolated snapshot.

Next native comparisons should use preregistered fixed-exposure views around both ends of the full bar, narrowband and nearby continuum, with an exact weak-bar placebo and replayed stock A/A. Compare stock and candidate linear images on common stretches and inspect physical optical-depth and support changes where available. Run frozen gates independently before any promotion.
