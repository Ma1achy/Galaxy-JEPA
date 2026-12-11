"""One exact fixed ESO SODA image/cube cutout; no alternatives."""
from hashlib import sha256
from http.client import HTTPSConnection
import json
import signal
from pathlib import Path
import sys
from urllib.parse import urlencode

packet=Path(__file__).resolve().parent
source="ivo://eso.org/ID?ADP.2017-06-14T09:12:09.449"
host="dataportal.eso.org"
plan={
    "ID":source,
    "CIRCLE":"41.579375 -30.272333444444445 0.001111111111111111",
    "BAND":"6.556e-7 6.634e-7",
}
cap=1_572_864
spec=json.loads((packet/"metadata-result.json").read_text())
assert spec["muse"]["datalink_service"]["accessURL"]=="https://dataportal.eso.org/dataPortal/soda/sync"
assert spec["muse"]["datalink_inputs"]["ID"]["value"]==source
assert spec["muse"]["nominal_r2_clearance_arcsec"]>22.
assert spec["reproducible_companion_plan"]["tentative_centre_icrs_deg"]==[41.579375,-30.272333444444445]
scope=json.loads((packet/"split-scope.json").read_text())
assert all(row["protected_aliases"]==0 and row["minimum_protected_clearance_arcsec"]>120
           for row in scope["checks"].values())
assert any(row["margin_arcsec"]>140 for row in scope["checks"]["manifest_iter13_extended.json"]["calibration_eligible_positive_parent_caps"])
path="/dataPortal/soda/sync?"+urlencode(plan)
receipt_path=packet/"soda-receipt.json"
target=packet/"r2-soda.local.fits"
assert not receipt_path.exists() and not target.exists(), "Single authorised trial already attempted"
assert sys.argv[1:]==["--fetch"]
receipt={"request_host":host,"request_path":path,"cutout_parameters":plan,
         "byte_cap":cap,"status":None,"body_bytes_read":0}
receipt_path.write_text(json.dumps(receipt,indent=2)+"\n")
def deadline(signum, frame):
    raise TimeoutError("Hard 30-second cutout deadline")
signal.signal(signal.SIGALRM,deadline)
signal.alarm(30)
conn=HTTPSConnection(host,timeout=22)
try:
    conn.request("GET",path,headers={"Accept-Encoding":"identity"})
    resp=conn.getresponse()
    size=resp.getheader("Content-Length")
    media=resp.getheader("Content-Type","").split(";")[0]
    receipt.update(status=resp.status, declared_content_length=size, content_type=media,
                   content_disposition=resp.getheader("Content-Disposition"),
                   location_header_present=bool(resp.getheader("Location")))
    assert resp.status==200 and not resp.getheader("Location")
    assert media in {"application/fits","application/x-fits","application/octet-stream"}
    assert resp.getheader("Content-Encoding","identity")=="identity"
    if size is not None:
        assert 0<int(size)<=cap
    blob=resp.read(cap)
    receipt["body_bytes_read"]=len(blob)
    receipt["sha256"]=sha256(blob).hexdigest()
    assert 2880<=len(blob)<=cap and len(blob)%2880==0 and blob.startswith(b"SIMPLE  =")
    assert (size is None and len(blob)<cap) or (size is not None and len(blob)==int(size))
    target.write_bytes(blob)
finally:
    receipt_path.write_text(json.dumps(receipt,indent=2)+"\n")
    conn.close()
    signal.alarm(0)
