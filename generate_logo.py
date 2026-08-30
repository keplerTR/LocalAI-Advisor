"""
Icon & Logo Generator for LocalAI Advisor
Generates modern high-res application logo and .ico file with glowing AI neural chip design.
"""

import os
from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

PNG_PATH = os.path.join(ASSETS_DIR, "logo.png")
ICO_PATH = os.path.join(ASSETS_DIR, "app_icon.ico")


def create_ai_logo(size=256):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. Background rounded container with modern dark gradient feel
    pad = 12
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=48,
        fill="#0F172A",
        outline="#38BDF8",
        width=6,
    )

    # 2. Glowing inner chip square
    chip_pad = 52
    draw.rounded_rectangle(
        [chip_pad, chip_pad, size - chip_pad, size - chip_pad],
        radius=24,
        fill="#1E293B",
        outline="#818CF8",
        width=4,
    )

    # 3. Microchip pins around the chip
    pin_color = "#38BDF8"
    pin_len = 16
    for i in [-30, 0, 30]:
        # Top & Bottom pins
        draw.line([size//2 + i, chip_pad - pin_len, size//2 + i, chip_pad], fill=pin_color, width=4)
        draw.line([size//2 + i, size - chip_pad, size//2 + i, size - chip_pad + pin_len], fill=pin_color, width=4)
        # Left & Right pins
        draw.line([chip_pad - pin_len, size//2 + i, chip_pad, size//2 + i], fill=pin_color, width=4)
        draw.line([size - chip_pad, size//2 + i, size - chip_pad + pin_len, size//2 + i], fill=pin_color, width=4)

    # 4. Neural Network nodes / Brain core inside chip
    center = size // 2
    nodes = [
        (center, center),             # Center node (large)
        (center - 32, center - 24),   # Top-left
        (center + 32, center - 24),   # Top-right
        (center - 34, center + 26),   # Bottom-left
        (center + 34, center + 26),   # Bottom-right
        (center, center - 42),        # Top
        (center, center + 42),        # Bottom
    ]

    # Draw neural synapse lines
    synapse_color = "#6366F1"
    for i in range(1, len(nodes)):
        draw.line([nodes[0], nodes[i]], fill=synapse_color, width=3)
    draw.line([nodes[1], nodes[2]], fill=synapse_color, width=2)
    draw.line([nodes[3], nodes[4]], fill=synapse_color, width=2)
    draw.line([nodes[1], nodes[3]], fill=synapse_color, width=2)
    draw.line([nodes[2], nodes[4]], fill=synapse_color, width=2)

    # Draw glowing node circles
    for idx, (x, y) in enumerate(nodes):
        r = 9 if idx == 0 else 6
        glow_fill = "#38BDF8" if idx == 0 else ("#A855F7" if idx % 2 == 0 else "#34D399")
        draw.ellipse([x - r, y - r, x + r, y + r], fill=glow_fill, outline="#FFFFFF", width=1)

    return img


def generate_assets():
    logo_img = create_ai_logo(256)
    logo_img.save(PNG_PATH, format="PNG")
    print(f">> Logo kaydedildi: {PNG_PATH}")

    # Generate multi-size .ICO
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    logo_img.save(ICO_PATH, format="ICO", sizes=sizes)
    print(f">> ICO ikonu kaydedildi: {ICO_PATH}")


if __name__ == "__main__":
    generate_assets()
