# EXP-0186 · Bounded Orion Bar archive execution

The preregistered endpoint did not connect. Each of the five frozen requests exhausted two connection attempts with ConnectTimeout before receiving HTTP headers. The service capabilities probe also timed out. The CDS status page reports degraded Strasbourg-hosted archive services. The timeout establishes an access blocker from this environment. It is not a statement about line strength, catalogue coverage or detectability. [Official CDS status](https://cds.unistra.fr/)

| Frozen request | Hard row cap | Attempts | Accepted response |
| --- | ---: | ---: | --- |
| Four-line inventory | 8 | 2 | Unavailable |
| Paδ spectrum window | 96 | 2 | Unavailable |
| Brγ spectrum window | 96 | 2 | Unavailable |
| H₂ 1–0 S(1) spectrum window | 96 | 2 | Unavailable |
| H₂ 1–0 O(5) spectrum window | 96 | 2 | Unavailable |

The frozen EXP-0180 and EXP-0186 replays passed before the first request. The exact endpoint, four wavelength windows, six inventory fields, three spectral fields, caps and VOTable status rules are unchanged. No spectral rows, bytes from spectra, or science pixels were accepted. The published H II and DF3 Paδ/Brγ ratios, DF3 S(1)/O(5) ratio and their independent uncertainty estimates remain unavailable from this execution. The pipeline retained the unavailable outcomes in [report.json](report.json). [Exact attempts and decisions](acquisition.json)

The official service lists alternate VizieR interfaces. The original TAP outcome does not support treating an ASU result as having a TAP QUERY_STATUS or no-overflow flag. This run did not retrieve science through a mirror or substitute published extinction estimates for measurements. The next authorized attempt can replay these exact requests when TAP connectivity is available, or use a separately verified mirror contract with the same aperture, column, row and wavelength bounds. [CDS mirror status](https://vizier.u-strasbg.fr/)

Run sh verify-execution.sh GALAXY_JEPA_ROOT EXP0180_PACKAGE_DIR. The offline replay rechecks both unchanged manifests, all source apertures and the unavailable report state. The online command is acquire.py GALAXY_JEPA_ROOT EXP0180_PACKAGE_DIR with the project Python.
