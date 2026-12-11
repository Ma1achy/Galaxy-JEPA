"""Build a display contact sheet from the actual snapshots."""
from pathlib import Path
from PIL import Image, ImageDraw

base = Path(__file__).resolve().parent
rows = [("stock-a", "Stock"), ("sky-off", "Sky components disabled"), ("god-ray-off", "God rays disabled")]
w,h=480,300
sheet=Image.new("RGB",(3*w+24,h+44),"white")
draw=ImageDraw.Draw(sheet)
for i,(filename,name) in enumerate(rows):
    left=6+i*(w+6)
    im=Image.open(base/"snapshots"/(filename+"-display.png")).convert("RGB")
    sheet.paste(im.resize((w,h), Image.Resampling.LANCZOS),(left,35))
    draw.text((left,12),name,fill="black")
sheet.save(base/"ablation-contact.jpg",quality=92)
