"""Execute only the frozen EXP-0220 422-range SCI/ERR acquisition."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import threading
from time import monotonic, sleep
from urllib.parse import urlencode, urlsplit

import requests
from urllib3.exceptions import HTTPError as Urllib3Error

p0186,p0205,p0208,p0214,p0220 = map(Path,sys.argv[1:6])
sys.path.insert(0,str(p0214))
from audit_payloads import exact_headers, RejectedTransfer, verify_bytes

ROOT = Path(__file__).resolve().parent
RAW = ROOT/"local-raw"
EXPECTED_PLAN = "2a296343977a99214193bac52947f8d15a0278b7f5942ddd8a63790c7dafb969"
EXPECTED_MANIFEST = "5e8f1c69f7354714350b04086d7cebe0d8a3a8025b9399ec7e0b6017b570ba4a"
EXPECT_BANDS = {"F212N":("jw01288-o001_t011_nircam_clear-f212n_i2d.fits","92317672"),
                "F210M":("jw01288-o001_t011_nircam_clear-f210m_i2d.fits","92317624"),
                "F770W":("jw01288-o015_t012_miri_f770w-sub128_i2d.fits","93456034")}
BUDGET = 143904
COUNT = 422
WORKERS = 4
RETRY_STATUS = (429,500,502,503,504)
thread_local = threading.local()
signal_stop = threading.Event()

def save_json(path,value):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(value,indent=2)+"\n")
    temp.replace(path)

def load_plan():
    raw_manifest = (p0220/"locked-acquisition-manifest.sha256").read_bytes()
    assert sha256(raw_manifest).hexdigest() == EXPECTED_MANIFEST
    for name in ("design.json","plan.py","plan.json"):
        source = "locked-acquisition-plan.py" if name == "plan.py" else name
        payload = (p0220/source).read_bytes()
        assert f"{sha256(payload).hexdigest()}  {name}" in raw_manifest.decode("ascii").splitlines()
    data = (p0220/"plan.json").read_bytes()
    assert sha256(data).hexdigest() == EXPECTED_PLAN
    rows = json.loads(data)["transfer_plan"]["ranges"]
    hdr = json.loads((p0205/"headers.json").read_text())
    records = json.loads((p0205/"products.json").read_text())
    assert len(rows) == COUNT and sum(r["expected_content_length"] for r in rows) == BUDGET
    assert {r["band"] for r in rows} == set(EXPECT_BANDS)
    seen = {}
    for r in rows:
        band,ext = r["band"],r["extension"]
        assert ext in ("SCI","ERR")
        expected_name,obsid = EXPECT_BANDS[band]
        known = records[band]
        assert known["dataRights"]=="PUBLIC" and str(known["obsid"])==obsid
        assert known["dataURL"] == f"mast:JWST/product/{expected_name}"
        m = hdr[band]
        prefix = "https://mast.stsci.edu/api/v0.1/Download/file?"
        assert r["url"] == m["url"] == prefix+urlencode({"uri":known["dataURL"]})
        assert urlsplit(r["url"]).hostname == "mast.stsci.edu"
        assert m["etag"] == r["if_match"] and re.fullmatch(r'"[0-9a-f]+(?:-[0-9a-f]+)?"',m["etag"],re.I)
        assert re.fullmatch(rf"{band}-{ext}-[0-9]{{3}}\.bin",r["filename"])
        hd = next(hdu for hdu in m["hdus"] if hdu["keywords"].get("EXTNAME")==ext)
        a,b = r["native_flat_indices_inclusive"]
        start = hd["data_start"]+4*a
        stop = hd["data_start"]+4*(b+1)-1
        assert r["request_range"] == f"bytes={start}-{stop}"
        assert r["expected_content_range"] == f"bytes {start}-{stop}/{m['file_bytes']}"
        assert hd["data_start"]<=start<=stop<hd["data_start"]+hd["data_bytes"]
        assert stop-start+1 == r["expected_content_length"]
        seen.setdefault((band,ext),[]).append((start,stop))
    for spans in seen.values():
        assert all(b<c for (_,b),(c,_) in zip(sorted(spans),sorted(spans)[1:]))
    assert len({r["filename"] for r in rows}) == COUNT
    return rows

def cap_pause(seconds):
    return not signal_stop.wait(seconds)

def session():
    if not hasattr(thread_local,"session"):
        thread_local.session = requests.Session()
        thread_local.session.trust_env = False
    return thread_local.session

def restore(span):
    p = RAW/span["filename"]
    marker = RAW/(span["filename"]+".json")
    if p.exists() != marker.exists():
        raise RejectedTransfer("Incomplete previously staged payload; fail without rerequesting")
    if p.exists():
        existing = json.loads(marker.read_text())
        exact_headers(span,existing)
        if p.is_symlink() or marker.is_symlink() or p.stat().st_size != span["expected_content_length"]:
            raise RejectedTransfer("Invalid local completed payload")
        verify_bytes(span,existing,p.read_bytes())
        return existing
    return None

def fetch(span):
    started = monotonic()
    attempts = []
    body_transferred = 0
    try:
        existing = restore(span)
        if existing is not None:
            return {"state":"reused checked payload","receipt":existing,"request_attempts":[]}
        for attempt in range(3):
            if signal_stop.is_set():
                return {"state":"stopped before request","request_attempts":attempts}
            try:
                response = session().get(span["url"],headers={"Range":span["request_range"],"If-Match":span["if_match"],
                                                              "Accept-Encoding":"identity"},stream=True,
                                         allow_redirects=False,timeout=(7,17))
            except (requests.ConnectTimeout,requests.ConnectionError,requests.ReadTimeout) as exc:
                attempts.append({"failure":type(exc).__name__,"reason":str(exc)[:350]})
                if attempt == 2 or not cap_pause((1.5,4.0)[attempt]):
                    raise RejectedTransfer("Pre-response connection retry budget exhausted")
                continue
            with response:
                status = response.status_code
                attempts.append({"http_status":status})
                if status in RETRY_STATUS:
                    delay = response.headers.get("Retry-After","")
                    if delay.isdigit() and int(delay) > 20:
                        raise RejectedTransfer("Server asked for backoff longer than the operation budget")
                    if attempt == 2:
                        raise RejectedTransfer("Transient server status retry budget exhausted")
                    if not cap_pause(max((1.5,4.0)[attempt],int(delay) if delay.isdigit() else 0)):
                        return {"state":"stopped before transient retry","request_attempts":attempts}
                    continue
                c = response.headers.get("Content-Length","")
                receipt = {"filename":span["filename"],"status":status,"url":response.url,
                           "etag":response.headers.get("ETag"),
                           "content_range":response.headers.get("Content-Range"),
                           "content_length":int(c) if c.isdigit() else None,
                           "content_encoding":response.headers.get("Content-Encoding","identity").lower(),
                           "redirected":bool(response.history) or response.is_redirect}
                exact_headers(span,receipt)
                if signal_stop.is_set():
                    return {"state":"stopped before body read","request_attempts":attempts}
                content = response.raw.read(span["expected_content_length"],decode_content=False)
                body_transferred = len(content)
                receipt["sha256"] = sha256(content).hexdigest()
                verify_bytes(span,receipt,content)
                receipt["received_utc"] = datetime.now(timezone.utc).isoformat()
                p = RAW/span["filename"]
                staged = p.with_suffix(".part")
                staged.write_bytes(content)
                staged.replace(p)
                save_json(RAW/(span["filename"]+".json"),receipt)
                return {"state":"accepted","receipt":receipt,"request_attempts":attempts,
                        "elapsed_s":round(monotonic()-started,3)}
        raise AssertionError("Loop exhausted without verdict")
    except (RejectedTransfer,requests.RequestException,Urllib3Error,OSError) as exc:
        signal_stop.set()
        return {"state":"rejected or unavailable","planned_file":span["filename"],"body_bytes_read":body_transferred,
                "reason":str(exc),"request_attempts":attempts,"elapsed_s":round(monotonic()-started,3)}

def persist(results,start,verdict):
    receipts = [row["receipt"] for row in results if "receipt" in row]
    total = sum(r["content_length"] for r in receipts)
    assert total<=BUDGET and len(receipts)<=COUNT
    report = {"state":verdict,"plan_sha256":EXPECTED_PLAN,"planned_range_count":COUNT,"planned_bytes":BUDGET,
              "received_verified_ranges":len(receipts),"received_verified_bytes":total,
              "live_request_attempts":sum(len(row["request_attempts"]) for row in results),
              "wall_seconds":round(monotonic()-start,3),
              "unavailable":[r for r in results if r["state"]=="rejected or unavailable"]}
    save_json(ROOT/"progress.json",report)
    save_json(ROOT/"receipts.json",receipts)
    return report

def download(rows):
    start = monotonic()
    RAW.mkdir(exist_ok=True)
    results = []
    # Preflight one exact wanted range from each of the three immutable products.
    first = [next(r for r in rows if r["band"]==band and r["extension"]=="SCI") for band in EXPECT_BANDS]
    rest = [r for r in rows if r not in first]
    for r in first:
        results.append(fetch(r))
        report = persist(results,start,"product contract preflight")
        if signal_stop.is_set():
            return persist(results,start,"stopped during product contract preflight")
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for index in range(0,len(rest),WORKERS):
            new = list(pool.map(fetch,rest[index:index+WORKERS]))
            results.extend(new)
            if signal_stop.is_set():
                return persist(results,start,"stopped on contract/transfer failure")
            if (index//WORKERS)%8 == 0:
                persist(results,start,"exact science/error ranges in progress")
    report = persist(results,start,"all exact science/error ranges verified")
    assert report["received_verified_ranges"] == COUNT and report["received_verified_bytes"] == BUDGET
    save_json(ROOT/"acquisition.json",report)
    return report

if __name__ == "__main__":
    rows = load_plan()
    action = sys.argv[6] if len(sys.argv)>6 else "dry-run"
    if action == "dry-run":
        print(json.dumps({"state":"offline dry-run verified","plan_sha256":EXPECTED_PLAN,
                          "count":len(rows),"bytes":BUDGET,"products":EXPECT_BANDS},indent=2))
    elif action == "run-exact-authorized":
        result = download(rows)
        print(json.dumps(result,indent=2))
        if result["state"] != "all exact science/error ranges verified":
            sys.exit(2)
    else:
        raise ValueError("Unrecognized action")
