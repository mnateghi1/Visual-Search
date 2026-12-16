from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "products"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

samples = [
    (1001, "#E8E8E8", "box"),
    (1002, "#D8E8F8", "bottle"),
    (1003, "#F5E2C8", "shoe"),
    (1004, "#DDE8D5", "box"),
    (1005, "#E8DDF0", "bottle"),
]

for product_id, background, shape in samples:
    image = Image.new("RGB", (518, 518), background)
    draw = ImageDraw.Draw(image)

    if shape == "box":
        draw.rectangle((130, 130, 390, 390), fill="#B77B45")
        draw.line((260, 130, 260, 390), fill="#754421", width=8)

    elif shape == "bottle":
        draw.rounded_rectangle(
            (190, 150, 330, 420),
            radius=30,
            fill="#4B86B4"
        )
        draw.rectangle((225, 100, 295, 155), fill="#777777")

    elif shape == "shoe":
        draw.ellipse((100, 240, 420, 390), fill="#333333")
        draw.polygon(
            [(120, 300), (250, 200), (390, 300), (400, 370), (120, 370)],
            fill="#D0A060"
        )

    output_path = OUTPUT_DIR / f"{product_id}.jpg"
    image.save(output_path, quality=95)

    print(f"Created: {output_path}")

print("\nSample images generated successfully!")
