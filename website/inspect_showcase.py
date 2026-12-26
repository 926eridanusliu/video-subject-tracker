"""Build a contact sheet of the published video for local review."""

from pathlib import Path
import cv2
from PIL import Image, ImageDraw

video = Path(__file__).resolve().parent / "assets/cat_showcase.webm"
capture = cv2.VideoCapture(str(video))
times = [0.5, 1.8, 3.2, 4.3, 5.8, 7.2, 8.5, 9.3, 10.5, 12.4, 14.5, 17.3]
sheet = Image.new("RGB", (1440, 4 * 270), "#ffffff")
draw = ImageDraw.Draw(sheet)
for n, second in enumerate(times):
    capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Cannot decode at {second}")
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((480, 270))
    x, y = (n % 3) * 480, (n // 3) * 270
    sheet.paste(image, (x, y))
    draw.text((x + 8, y + 5), f"{second:.1f}s", fill="white", stroke_width=2, stroke_fill="black")
capture.release()
out = Path("/tmp/cat-showcase-contact.jpg")
sheet.save(out, quality=85)
print(out)
