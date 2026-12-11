import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import subprocess
import sys

import numpy as np

from analyse import PAIRS, frozen_geometry, gates, measurement_status, needed_rows, pressure_mask, read_census, strict_footprint, symmetric_window, window_metrics

class FrozenMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=json.loads(Path("prospective.json").read_text())
        cls.base=json.loads(Path("layout-448.json").read_text())

    def test_prospective_geometry_preserves_404_angles_and_exact_crop(self):
        r,theta,sectors,p,collar=frozen_geometry(self.base,self.plan)
        self.assertEqual(len(theta),404)
        self.assertEqual([len(v) for v in sectors.values()],[53,90,90,90,81])
        crop=self.plan["fixed_crop_for_collar_sidebands"]
        local=collar-np.array([crop["x"],crop["y"]])
        self.assertTrue(strict_footprint(np.ones((crop["height"],crop["width"]),bool),local).all())
        self.assertTrue(strict_footprint(pressure_mask(1344,[]),collar).all())
        self.assertTrue(strict_footprint(pressure_mask(1344,[]),p).all())
        i=needed_rows(r,symmetric_window(self.base["radii_eq_px"][7]))
        self.assertTrue((len(i)>10) and (r[i[0]]<self.base["radii_eq_px"][7]<r[i[-1]]))

    def test_any_actual_bad_corner_invalidates_fixed_collar_without_reducing_rays(self):
        _,theta,_,_,collar=frozen_geometry(self.base,self.plan)
        x,y=np.floor(collar[0,0]).astype(int)
        tile=int((y//16)*(1344//16)+x//16)
        valid=strict_footprint(pressure_mask(1344,[tile]),collar)
        self.assertEqual(valid.shape[1],len(theta))
        self.assertFalse(valid[0,0])
        self.assertFalse(np.all(valid))

    def test_primary_measurement_requires_full_collar(self):
        self.assertEqual(measurement_status(True,True),("measured",0))
        self.assertEqual(measurement_status(True,False),("collar_unsupported",3))
        self.assertEqual(measurement_status(False,True),("blocked",2))

    def test_unsupported_collar_preserves_covered_outer_control_end_to_end(self):
        _,_,_,_,collar=frozen_geometry(self.base,self.plan)
        n=self.plan["selection"]["detector_size"]
        crop=self.plan["fixed_crop_for_collar_sidebands"]
        x,y=map(int,np.floor(collar[0,0]))
        side=n//16
        tile=(y//16)*side+x//16
        tiles=side**2
        words=np.zeros(5*tiles,dtype="<u4")
        words[2*tile]=2
        words[2*tiles+tile]=1|(1<<13)
        words[3*tiles+tile]=2
        words[4*tiles+tile+1:]=1
        with TemporaryDirectory() as scratch:
            dst=Path(scratch)
            specs={}
            files=[("file","rasterSha256","frame.f32",np.ones((3,n,n),dtype="<f4")),
                ("emissionFile","emissionHash","emission.f32",np.zeros((crop["height"],crop["width"],4),dtype="<f4")),
                ("transmissionFile","transmissionHash","transmission.f32",np.ones((crop["height"],crop["width"],4),dtype="<f4")),
                ("censusFile","metaHash","frame.u32",words)]
            for file,digest,name,array in files:
                blob=array.tobytes()
                (dst/name).write_bytes(blob)
                specs.update({file:name,digest:sha256(blob).hexdigest()})
            frames=[]
            for tag in (*PAIRS,*PAIRS.values()):
                controls=dict.fromkeys(("macroHash","baseHash","residualHash","weightsHash","obsHash","lutHash"),"same")
                frames.append({**specs,**controls,"tag":tag,"pressure":[tile],"activeSlots":2,"crop":crop})
            record={"runnerComplete":True,"errors":[],"adapterCaps":{"supported":True,"nativePairs":1},
                "size":n,"frames":frames}
            (dst/"result.json").write_text(json.dumps(record))
            result=subprocess.run([sys.executable,str(Path(__file__).with_name("analyse.py")),scratch],
               capture_output=True,text=True,check=False)
            self.assertEqual(result.returncode,3,result.stderr)
            report=json.loads(result.stdout)
            self.assertEqual(report["status"],"collar_unsupported")
            self.assertTrue(report["exact_repeat_controls"])
            self.assertFalse(report["windows"]["central_collar"]["covered"])
            self.assertNotIn("raster",report["windows"]["central_collar"])
            self.assertTrue(report["windows"]["outer_179p72"]["covered"])
            self.assertIn("raster",report["windows"]["outer_179p72"])

    def test_exact_interpolation_support_has_no_rounding_loophole(self):
        mask=np.ones((2,2),bool)
        mask[1,1]=False
        samples=np.array([[[0.,0.],[1e-8,1e-8],[0.,1.]]])
        self.assertEqual(strict_footprint(mask,samples).tolist(),[[True,False,True]])

    def test_manufactured_transport_collar_has_expected_contrast(self):
        rays=np.zeros((9,404,2))
        rays[:3,:,:]=1
        a=np.array([np.ones((2,2))]*4)
        a[0,1,1]=np.e
        rays[:3,:,:]=[1,1]
        arms={k:a for k in ("off","dust-only","emitters","combined")}
        results=window_metrics(arms,rays,{},4)
        self.assertAlmostEqual(results[0]["sectors"]["all"]["legacy"],1)
        self.assertEqual(results[0]["sectors"]["all"]["interaction"],0)

class NativeWords(unittest.TestCase):
    def setUp(self):
        scratch=TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root=Path(scratch.name)
        self.crop={"x":0,"y":0,"width":2,"height":2}
        self.census=np.array([1,0,1|(1<<13),1,0],dtype="<u4")
        self.frames={}
        for tag in (*PAIRS.keys(),*PAIRS.values()):
            row=dict.fromkeys(("macroHash","baseHash","residualHash","weightsHash","obsHash","lutHash"),"identical")
            row.update({"activeSlots":2,"pressure":[],"crop":self.crop})
            self.frames[tag]=row
            self.write(row,"censusFile","metaHash",tag+".u32",self.census.tobytes())
            for kind,file,digest,shape in [
                ("raster","file","rasterSha256",(3,16,16)),
                ("emission","emissionFile","emissionHash",(2,2,4)),
                ("transmission","transmissionFile","transmissionHash",(2,2,4)),
            ]:
                self.write(row,file,digest,tag+"-"+kind+".f32",np.zeros(shape,dtype="<f4").tobytes())

    def write(self,row,file,digest,name,blob):
        (self.root/name).write_bytes(blob)
        row[file]=name
        row[digest]=sha256(blob).hexdigest()

    def change_zero_sign(self,row,file,digest):
        raw=bytearray((self.root/row[file]).read_bytes())
        raw[3]=0x80
        self.write(row,file,digest,row[file],raw)

    def test_raster_signed_zero_fails_native_gate(self):
        self.change_zero_sign(self.frames["restore"],"file","rasterSha256")
        rows,valid=gates(self.root,self.frames,16,self.crop,1)
        self.assertFalse(valid)
        self.assertFalse(rows["off"]["exact_outside_pressure"]["raster"])

    def test_crop_signed_zero_fails_native_gate(self):
        self.change_zero_sign(self.frames["emitters-repeat"],"transmissionFile","transmissionHash")
        rows,valid=gates(self.root,self.frames,16,self.crop,1)
        self.assertFalse(valid)
        self.assertFalse(rows["emitters"]["exact_outside_pressure"]["transmission"])

    def test_census_hash_failure_is_rejected(self):
        self.frames["restore"]["metaHash"]="0"*64
        with self.assertRaisesRegex(ValueError,"Byte hash mismatch"):
            gates(self.root,self.frames,16,self.crop,1)

    def test_valid_hash_cannot_bypass_packed_count_check(self):
        row=self.frames["restore"]
        census=self.census.copy()
        census[2]^=1<<13
        self.write(row,"censusFile","metaHash",row["censusFile"],census.tobytes())
        with self.assertRaisesRegex(ValueError,"Unexpected packed cursor count"):
            gates(self.root,self.frames,16,self.crop,1)

    def test_manifest_cannot_hide_or_add_pressure(self):
        row=self.frames["restore"]
        row["pressure"]=[0]
        with self.assertRaisesRegex(ValueError,"Pressure mismatch"):
            gates(self.root,self.frames,16,self.crop,1)
        row["pressure"]=[]
        actual=np.array([2,0,1|(1<<13),2,0],dtype="<u4")
        self.write(row,"censusFile","metaHash",row["censusFile"],actual.tobytes())
        with self.assertRaisesRegex(ValueError,"Pressure mismatch"):
            gates(self.root,self.frames,16,self.crop,1)
        row["pressure"]=[0]
        _,truth=read_census(self.root,row,16,1)
        self.assertEqual(truth,[0])

if __name__=="__main__":
    unittest.main()
