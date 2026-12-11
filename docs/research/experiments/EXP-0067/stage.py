from pathlib import Path
base=Path(__file__).parent
target=base/'probe/web/src/photometric/spectra.ts'
source=target.read_text()
marker="""      kExt[c] = tab.kExt;

      // Hubble Heritage"""
replacement="""      kExt[c] = tab.kExt;
      const isolateF657nNebular = obs.presentMode === 2 && c === 1 &&
        obs.bandIds[0] === 'hst.wfc3.f657n' &&
        bid === 'hst.wfc3.f657n' && obs.bandIds[2] === 'hst.acs.f814w';

      // Hubble Heritage"""
assert source.count(marker)==1
source=source.replace(marker,replacement)
marker='lut[offSc + idx + c] = (tab.sc[iz]?.[ia] ?? 0) * fluxScale;'
assert source.count(marker)==1
target.write_text(source.replace(marker,'lut[offSc + idx + c] = isolateF657nNebular ? 0 : (tab.sc[iz]?.[ia] ?? 0) * fluxScale;'))
