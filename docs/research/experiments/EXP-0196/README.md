# EXP-0196 · Complete Orion IFU plane transfer feasibility

The three complete 133×259 NIRSpec spatial footprints fit inside the pre-existing positive Orion 2MASS DEV footprint. The fixed wavelength windows can be encoded in 16 contiguous byte ranges totaling 97,553,904 bytes (93.04 MiB). This offline feasibility test opened no science or quality payloads.

## Full-footprint certificate

The replay checks both frozen catalogue hashes, the previously admitted M42 object identity, all cached SCI headers and the exact earlier selected wavelength centres. In each cube the FITS pixel-edge rectangle includes all four outer edges, from −0.5 to the dimension minus 0.5 on each spatial axis. The undistorted separable TAN maps send those edges to great-circle arcs. Each mapped quadrilateral is convex and lies within the same small geodesically convex cap as all four vertices. This certifies the entire detector footprint, including padded raster corners. The attached ERR, DQ and WMAP arrays match the SCI dimensions and show no conflicting WCS metadata. [JWST cube product format](https://jwst-pipeline.readthedocs.io/en/3.0.0/jwst/data_products/science_products.html)

| Cube | Minimum margin inside positive parent inscribed cap | Minimum margin inside earlier 120″ geometric envelope | Minimum conservative protected margin |
| --- | ---: | ---: | ---: |
| G140H | 124.5701″ | 105.4154″ | 108,366.38″ |
| G235H | 124.5537″ | 105.4352″ | 108,366.40″ |
| G395H | 124.5385″ | 105.4275″ | 108,366.41″ |

The parent radius is 252″, conservatively inscribed in its 0.14° square. The 120″ envelope was previously used for metadata and anonymous source-support counts. It supplies an additional geometric witness, independent of that earlier data-access decision. Protected clearances subtract conservative bounding radii of both the product and the protected footprint. All four corners and both per-manifest margins are in [plan.json](plan.json). No protected identifiers are emitted.

## Exact transfer cost

| Window | Inclusive zero-based planes | Ranges | Payload bytes |
| --- | --- | ---: | ---: |
| Paδ | 130–167 | 4 | 20,943,776 |
| Brγ | 1254–1301 | 4 | 26,455,296 |
| H₂ S(1) | 1142–1189 | 4 | 26,455,296 |
| H₂ O(5) | 527–569 | 4 | 23,699,536 |
| **Total** | | **16** | **97,553,904** |

One range per extension and wavelength window preserves the original channel centres. It transfers no extra spectral planes, FITS padding or other HDUs. The response includes 95,405,664 additional spatial bytes (97.80% of the total) compared with the guarded template-row plan’s 2,148,240 bytes over 36,516 requests. This is a moderate one-off transfer with far less request overhead, and the additional contents remain in the already verified DEV sky footprint. Future processing can retain only the exact aperture quantities. A full-plane byte response can still contain flagged or unilluminated pixels. [S3 single-range contract](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html)

The frozen plan spells out each conditional ETag, exact URL, immutable object length and required Content-Range. It does not authorize wider wavelength or spatial retrieval. Run sh replay.sh GALAXY_JEPA_ROOT EXP0180_PACKAGE_DIR EXP0186_PACKAGE_DIR EXP0192_PACKAGE_DIR to verify cached provenance and reconstruct the byte plan offline.

For the repository-native replay, extract [the EXP-0192 archive](../EXP-0192/replay.tar.gz) into scratch. Pass the renderer worktree, the tracked EXP-0180 and EXP-0186 directories, and the extracted EXP-0192 directory to `replay.sh`. Set `PYTHON` to a Python interpreter with Astropy and NumPy.
