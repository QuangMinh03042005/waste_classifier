from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(r"D:\workspace\waste_classifier")
data = root / "data"
out = root / "slides" / "figures" / "problem_examples.png"

top = [
    ("raw/realwaste/RealWaste/Glass/Glass_101.jpg", "glass"),
    ("raw/realwaste/RealWaste/Metal/Metal_107.jpg", "metal"),
    ("raw/realwaste/RealWaste/Cardboard/Cardboard_114.jpg", "cardboard"),
]
bottom = [
    ("raw/realwaste/RealWaste/Plastic/Plastic_10.jpg", "plastic"),
    ("raw/realwaste/RealWaste/Plastic/Plastic_103.jpg", "plastic"),
    ("raw/realwaste/RealWaste/Paper/Paper_11.jpg", "paper"),
]

CELL = 300
GAP = 12
LABEL_H = 34
PAD = 18
W = PAD * 2 + CELL * 3 + GAP * 2
H = PAD * 2 + (CELL + LABEL_H) * 2 + GAP + 26

canvas = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(canvas)
font_path = r"C:\Windows\Fonts\arial.ttf"
font = ImageFont.truetype(font_path, 20)
small = ImageFont.truetype(font_path, 15)

draw.text((PAD, 4), "Các cặp dễ nhầm trong dữ liệu", font=font, fill=(45, 45, 45))

def crop_square(im):
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((CELL, CELL))

for row, items in enumerate([top, bottom]):
    y = 26 + PAD + row * (CELL + LABEL_H + GAP)
    for col, (rel, label) in enumerate(items):
        x = PAD + col * (CELL + GAP)
        im = Image.open(data / rel).convert("RGB")
        canvas.paste(crop_square(im), (x, y))
        draw.rectangle([x, y, x + CELL - 1, y + CELL - 1], outline=(210, 210, 210), width=1)
        tw = draw.textlength(label, font=font)
        draw.text((x + (CELL - tw) / 2, y + CELL + 5), label, font=font, fill=(30, 30, 30))

draw.text((PAD, H - 22), "RealWaste: cùng một vật liệu, ngoại hình và bối cảnh rất khác",
          font=small, fill=(95, 95, 95))
canvas.save(out)
print(out, canvas.size)