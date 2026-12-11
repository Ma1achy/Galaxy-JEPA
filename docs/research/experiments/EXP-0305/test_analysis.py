import copy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analyse import measure, registered_points, strict_footprint


class Gates(unittest.TestCase):
    def make_capture(self, root, pressure=None):
        fixture=json.loads(Path("fixture.json").read_text())
        geom=json.loads(Path("geometry.json").read_text())
        n=fixture["size"]
        crop=geom["crop"]
        tiles=(n//16)**2
        radar=np.ones((3,n,n),"<f4").tobytes()
        crop_data=np.ones((crop["height"],crop["width"],4),"<f4").tobytes()
        census=np.zeros(tiles*5,"<u4")
        if pressure is not None:
            census[2*pressure]=2
            census[2*tiles+pressure]=1|(1<<13)
            census[3*tiles+pressure]=2
            census[4*tiles+pressure+1:]=1

        def store(tag, suffix, blob):
            name=tag+suffix
            (root/name).write_bytes(blob)
            return name,sha256(blob).hexdigest()

        frames=[]
        for tag in ("off","dust","dust-repeat","restore"):
            arm="dust" if tag.startswith("dust") else "off"
            q=fixture["expected"][arm]
            params=copy.copy(fixture["pinned"]["params"])
            if arm=="dust":
                params["diagnosticMergerGasSheet"]="dust"
            row=dict(tag=tag,time=0,params=params,camera=fixture["pinned"]["camera"],obs=fixture["pinned"]["obs"],
                     baseCount=q["baseCount"],macroCount=q["macroCount"],budget=q["ledger"],macroHash=q["macro"],
                     activeSlots=5000,residualHash=q["residual"],baseHash=q["base"],weightsHash="weights",
                     obsHash="obs",lutHash="lut",pressure=[] if pressure is None else [pressure],
                     liveFrames=False,crop=crop,shape=[3,n,n])
            row["file"],row["rasterSha256"]=store(tag,".f32",radar)
            row["censusFile"],row["metaHash"]=store(tag,".u32",census.tobytes())
            row["emissionFile"],row["emissionHash"]=store(tag,".emission",crop_data)
            row["transmissionFile"],row["transmissionHash"]=store(tag,".transmission",crop_data)
            frames.append(row)
        meta=dict(runnerComplete=True,size=n,errors=[],frames=frames,fixture=fixture["scene"],
                  bands=fixture["bands"],adapterCaps=dict(nativePairs=32_000_000,supported=True))
        (root/"result.json").write_text(json.dumps(meta))
        return (root,meta,geom,fixture)

    def test_pressure_and_bilinear(self):
        mask=np.ones((2,2),dtype=bool)
        mask[1,1]=False
        self.assertEqual(strict_footprint(mask,np.array([[0,0],[.5,.5],[0,.5]])).tolist(),
                         [True,False,True])

    def test_signed_zero(self):
        with TemporaryDirectory() as p:
            root,meta,geo,fix=self.make_capture(Path(p))
            meta_file=root/"result.json"
            for tag,word in [("off",0),("restore",0x80000000)]:
                row=next(f for f in meta["frames"] if f["tag"]==tag)
                target=root/row["file"]
                words=np.frombuffer(target.read_bytes(),dtype="<u4").copy()
                words[0]=word
                blob=words.tobytes()
                target.write_bytes(blob)
                row["rasterSha256"]=sha256(blob).hexdigest()
            meta_file.write_text(json.dumps(meta))
            result=measure(root,meta,geo,fix)
            self.assertEqual(result["status"],"rejected exact native repeat gate")
            self.assertEqual(result["repeat_checks"]["off"]["buffers"]["raster"]["changed_words"],1)

    def test_complete(self):
        with TemporaryDirectory() as p:
            result=measure(*self.make_capture(Path(p)))
            self.assertEqual(result["status"],"measured")
            self.assertEqual(result["windows"]["collar"]["valid_angles"],360)
            self.assertEqual(result["windows"]["collar"]["metrics"]["log_native_transmission"]["dust_minus_off"]["mean_contrast"],[0]*3)

    def test_mismatch_census(self):
        with TemporaryDirectory() as p:
            root,meta,geo,fix=self.make_capture(Path(p))
            meta["frames"][0]["pressure"]=[1]
            (root/"result.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"Declared pressure differs"):
                measure(root,meta,geo,fix)

    def test_limited_collar_leaves_outer(self):
        geo=json.loads(Path("geometry.json").read_text())
        central=registered_points(geo,geo["windows_center_inner_outer_rd"]["collar"])[0,0]
        x,y=np.floor(central).astype(int)
        tile=int((y//16)*28+x//16)
        with TemporaryDirectory() as p:
            result=measure(*self.make_capture(Path(p),pressure=tile))
            self.assertEqual(result["status"],"collar unavailable at registered extent")
            self.assertLess(result["windows"]["collar"]["valid_angles"],360)
            self.assertEqual(result["windows"]["third_ring_control"]["valid_angles"],360)

    def test_census_capacity_above_raw(self):
        with TemporaryDirectory() as p:
            root,meta,geo,fix=self.make_capture(Path(p))
            row=meta["frames"][0]
            path=root/row["censusFile"]
            words=np.frombuffer(path.read_bytes(),dtype="<u4").copy()
            words[2*784]=1
            path.write_bytes(words.tobytes())
            row["metaHash"]=sha256(words.tobytes()).hexdigest()
            (root/"result.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"Inconsistent native census"):
                measure(root,meta,geo,fix)

    def test_census_nonzero_first_offset(self):
        with TemporaryDirectory() as p:
            root,meta,geo,fix=self.make_capture(Path(p))
            row=meta["frames"][0]
            path=root/row["censusFile"]
            words=np.frombuffer(path.read_bytes(),dtype="<u4").copy()
            words[4*784:]=1
            path.write_bytes(words.tobytes())
            row["metaHash"]=sha256(words.tobytes()).hexdigest()
            (root/"result.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"Inconsistent native census"):
                measure(root,meta,geo,fix)

    def test_failure_marker(self):
        with TemporaryDirectory() as p:
            root,meta,geo,fix=self.make_capture(Path(p))
            meta["runnerComplete"]=False
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                measure(root,meta,geo,fix)

    def test_tampered_native_array(self):
        with TemporaryDirectory() as p:
            root,meta,geo,fix=self.make_capture(Path(p))
            target=root/meta["frames"][0]["file"]
            words=np.frombuffer(target.read_bytes(),dtype="<u4").copy()
            words[0]^=3
            target.write_bytes(words.tobytes())
            with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
                measure(root,meta,geo,fix)


if __name__ == "__main__":
    unittest.main()
