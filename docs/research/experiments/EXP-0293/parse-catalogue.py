"""Extract only the four named moment products from the already bounded NAOJ metadata HTML."""
import html
import json
import math
from pathlib import Path
import re
import sys

text=Path(sys.argv[1]).read_text()
ids={"ALMA00000004","ALMA00000009","ALMA00000053","ALMA00000057"}
records=[]
for row in re.findall(r"<tr\b.*?</tr>",text,re.I|re.S):
    values=[" ".join(html.unescape(re.sub(r"<[^>]*>"," ",value)).split())
            for value in re.findall(r"<td\b[^>]*>(.*?)</td>",row,re.I|re.S)]
    if len(values)!=18 or values[1] not in ids:
        continue
    source=re.search(r'id="VOC_IMG_'+values[1]+r'_1" data-poly="([^"]+)"',row)[1]
    corners=[[math.degrees(float(a)),math.degrees(float(b))]
             for a,b in re.findall(r"\((-?[0-9.]+)\s*,\s*(-?[0-9.]+)\)",source)]
    assert len(corners)==4 and 180<corners[0][0]<181 and -19<corners[0][1]<-18
    records.append({"id":values[1],"filename":values[-1],"band":values[9],
                    "dimensions":values[12],"pixel_scale_arcsec":float(values[13].split(",")[0]),
                    "registered_date":values[-2],"catalogue_file_type":values[11],
                    "catalogue_nominal_reference_frequency_ghz":values[10],
                    "archive_polygon_icrs_deg":corners})
assert {r["id"] for r in records}==ids
print(json.dumps(sorted(records,key=lambda row:row["id"]),indent=2))
