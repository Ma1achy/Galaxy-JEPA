"""Forward-model multi-wavelength observation operator & declarative Band Registry.

Implements §4.1A of ``docs/spec/rosse_3dgs_sr_bridge.md``: compare every observation in
its own native pixel grid, WCS, and PSF using ``BandSpec`` entries without ever degrading
sharp space images to ground seeing.
"""

from __future__ import annotations

from galaxy_jepa.observation.band_spec import (
    AuxPhysicalTarget,
    BandRegistry,
    BandSpec,
    MaskBit,
    ObservationContext,
    load_band_registry,
)
from galaxy_jepa.observation.operator import ForwardObservationOperator, ObservationOutput

__all__ = [
    "AuxPhysicalTarget",
    "BandRegistry",
    "BandSpec",
    "ForwardObservationOperator",
    "MaskBit",
    "ObservationContext",
    "ObservationOutput",
    "load_band_registry",
]
