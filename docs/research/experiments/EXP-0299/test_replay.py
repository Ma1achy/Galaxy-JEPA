"""Run the analyser on exact EXP-0296 inputs with manufactured group assignment."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from annular import prevent

ROOT = Path(__file__).parent
SOURCE = Path(sys.argv.pop(1)).resolve()

class Replay(unittest.TestCase):
    def setUp(self):
        prior = json.loads((SOURCE / "result.json").read_text())
        frames = {frame["tag"]:frame for frame in prior["frames"]}
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        for entry in SOURCE.iterdir():
            if entry.is_file() and entry.name != "result.json":
                (self.path / entry.name).symlink_to(entry)
        assignments = {
            "off":"off", "macro-only":"off", "camera-only":"emitters", "emitters":"emitters",
            "emitters-repeat":"emitters-repeat", "camera-only-repeat":"emitters-repeat",
            "macro-only-repeat":"restore", "restore":"restore"
        }
        self.record = dict(prior,frames=[dict(frames[value],tag=key) for key,value in assignments.items()])

    def tearDown(self):
        self.temp.cleanup()

    def analyze(self):
        (self.path / "result.json").write_text(json.dumps(self.record))
        return subprocess.run([sys.executable, "-B", str(ROOT / "factorial.py"), str(self.path), str(SOURCE)],
                              capture_output=True,text=True,check=False)

    def test_one_manufactured_null_group(self):
        reply=self.analyze()
        self.assertEqual(reply.returncode,0,reply.stderr)
        data=json.loads(reply.stdout)
        self.assertTrue(data["exact_repeat_and_archive_controls"])
        self.assertEqual(data["angular_support"],404)
        for band,details in data["factorial"]["raster"].items():
            with self.subTest(band=band):
                result=details["all"]["outer_179p72"]
                self.assertEqual(result["macro_at_legacy_camera"],0)
                self.assertEqual(result["interaction"],0)
                self.assertLess(result["camera_at_legacy_macro"],-.2)

    def test_failed_repeat_exits_nonzero(self):
        keyed={frame["tag"]:frame for frame in self.record["frames"]}
        repeat=keyed["macro-only-repeat"]
        for key in ("file","rasterSha256"):
            repeat[key]=keyed["emitters"][key]
        reply=self.analyze()
        self.assertEqual(reply.returncode,1,reply.stderr)
        self.assertFalse(json.loads(reply.stdout)["exact_repeat_and_archive_controls"])

    def change_signed_zero(self, frame):
        original=(self.path / frame["file"]).read_bytes()
        words=np.frombuffer(original,dtype="<u4").reshape(3,448,448).copy()
        mask=np.full((448,448),True)
        prevent(mask,[41,69,71,713])
        band,row,col=np.argwhere((words==0)&mask)[0]
        words[band,row,col]=0x80000000
        filename=frame["tag"]+"-minus-zero.f32"
        raw=words.tobytes()
        (self.path / filename).write_bytes(raw)
        frame["file"]=filename
        frame["rasterSha256"]=sha256(raw).hexdigest()

    def test_signed_zero_repeat_is_a_word_mismatch(self):
        frame=next(f for f in self.record["frames"] if f["tag"]=="macro-only-repeat")
        self.change_signed_zero(frame)
        reply=self.analyze()
        self.assertEqual(reply.returncode,1,reply.stderr)
        data=json.loads(reply.stdout)
        self.assertFalse(data["repeats"]["macro-only"]["exact_outside_union"]["raster"])

    def test_signed_zero_archive_is_a_word_mismatch_even_when_repeat_matches(self):
        for frame in self.record["frames"]:
            if frame["tag"] in ("off","restore"):
                self.change_signed_zero(frame)
        reply=self.analyze()
        self.assertEqual(reply.returncode,1,reply.stderr)
        data=json.loads(reply.stdout)
        self.assertTrue(data["repeats"]["off"]["exact_outside_union"]["raster"])
        self.assertFalse(data["archived_native_controls"]["off"]["raster"])

    def test_declared_pressure_cannot_override_census(self):
        frame=next(f for f in self.record["frames"] if f["tag"]=="macro-only-repeat")
        frame["pressure"]=[0,*frame["pressure"]]
        reply=self.analyze()
        self.assertEqual(reply.returncode,1)
        self.assertIn("Pressure mismatch against native census",reply.stderr)

    def test_census_payload_must_match_digest(self):
        frame=next(f for f in self.record["frames"] if f["tag"]=="macro-only-repeat")
        raw=bytearray((self.path / frame["censusFile"]).read_bytes())
        raw[0]^=1
        filename="tampered-census.u32"
        (self.path / filename).write_bytes(raw)
        frame["censusFile"]=filename
        reply=self.analyze()
        self.assertEqual(reply.returncode,1)
        self.assertIn("Byte hash mismatch "+filename,reply.stderr)

    def test_forged_digest_cannot_bypass_packed_count_check(self):
        frame=next(f for f in self.record["frames"] if f["tag"]=="macro-only-repeat")
        words=np.fromfile(self.path / frame["censusFile"],dtype="<u4")
        words[2*(448//16)**2]^=1<<13
        filename="malformed-census.u32"
        raw=words.tobytes()
        (self.path / filename).write_bytes(raw)
        frame["censusFile"]=filename
        frame["metaHash"]=sha256(raw).hexdigest()
        reply=self.analyze()
        self.assertEqual(reply.returncode,1)
        self.assertIn("Unexpected packed cursor count "+filename,reply.stderr)

    def test_missing_runner_completion_rejected(self):
        self.record["runnerComplete"]=False
        reply=self.analyze()
        self.assertEqual(reply.returncode,1)
        self.assertIn("Incomplete or failed native run",reply.stderr)

if __name__ == "__main__":
    unittest.main()
