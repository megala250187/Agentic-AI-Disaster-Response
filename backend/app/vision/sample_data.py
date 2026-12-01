"""Offline sample image generator for Chennai urban flood Phase 1 demonstration."""

from io import BytesIO

from PIL import Image, ImageDraw


def generate_chennai_flood_sample_image() -> bytes:
    """Create a synthetic Chennai urban flood scene PNG in memory for demo/offline use."""
    width, height = 960, 540
    img = Image.new("RGB", (width, height), color=(178, 198, 214))
    draw = ImageDraw.Draw(img)

    # Sky / monsoon clouds
    draw.rectangle([0, 0, width, 165], fill=(142, 164, 184))
    draw.ellipse([70, 25, 310, 95], fill=(116, 136, 156))
    draw.ellipse([480, 18, 790, 98], fill=(110, 130, 150))

    # Flooded arterial road & water surface
    draw.rectangle([0, 165, width, height], fill=(72, 108, 128))
    for y in range(210, height, 34):
        draw.line([(20, y), (width - 20, y + 6)], fill=(96, 136, 156), width=2)

    # Elevated concrete median / shelter platform on left
    draw.rectangle([30, 270, 240, 360], fill=(150, 148, 142), outline=(95, 95, 95), width=2)

    # Stranded people on elevated platform
    for px in (80, 130, 175):
        draw.ellipse([px - 10, 215, px + 10, 235], fill=(230, 185, 150))  # head
        draw.rectangle([px - 12, 236, px + 12, 275], fill=(220, 68, 55))  # high-vis shirt

    # Partially submerged city bus (center-right)
    draw.rectangle([420, 190, 700, 315], fill=(225, 182, 52), outline=(60, 50, 20), width=3)
    draw.rectangle([435, 205, 515, 250], fill=(180, 215, 235))
    draw.rectangle([528, 205, 608, 250], fill=(180, 215, 235))
    draw.rectangle([620, 205, 685, 250], fill=(180, 215, 235))

    # Partially submerged cars
    draw.rectangle([265, 355, 415, 425], fill=(195, 58, 58), outline=(50, 20, 20), width=2)
    draw.polygon([(290, 355), (320, 322), (378, 322), (398, 355)], fill=(195, 58, 58))

    draw.rectangle([520, 385, 675, 455], fill=(235, 238, 242), outline=(60, 60, 65), width=2)
    draw.polygon([(545, 385), (575, 352), (632, 352), (654, 385)], fill=(235, 238, 242))

    # Rescue / relief truck on far right
    draw.rectangle([735, 250, 915, 375], fill=(46, 118, 72), outline=(25, 60, 38), width=3)
    draw.rectangle([850, 278, 915, 375], fill=(215, 220, 225), outline=(45, 50, 55), width=2)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
