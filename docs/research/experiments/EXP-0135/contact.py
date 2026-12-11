"""Compare actual display snapshots with their original exposure."""
from pathlib import Path
from PIL import Image, ImageDraw

base=Path(__file__).resolve().parent
renders=[("stock-a","Stock"),("stellar-shell-off","Stellar-shell flag off"),
         ("deep-field-off","Deep field off"),("ifn-off","IFN off"),
         ("all-sky-off","All three off")]
w,h=360,225
sheet=Image.new("RGB",(len(renders)*(w+6)+6,h+38),"white")
draw=ImageDraw.Draw(sheet)
for i,(tag,label) in enumerate(renders):
    left=6+i*(w+6)
    im=Image.open(base/"snapshots"/f"{tag}-display.png").convert("RGB")
    sheet.paste(im.resize((w,h),Image.Resampling.LANCZOS),(left,30))
    draw.text((left,10),label,fill="black")
sheet.save(base/"sky-components-contact.jpg",quality=94)
