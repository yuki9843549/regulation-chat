"""規程のページを画像にして、根拠の項に色を付ける。"""
import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageDraw

SCALE = 1.6
COLOR = (255, 240, 150)


def render(path, page_no: int, boxes) -> Image.Image:
    pdf = pdfium.PdfDocument(path)
    try:
        page = pdf[page_no - 1]
        height = page.get_height()
        image = page.render(scale=SCALE).to_pil().convert("RGB")
    finally:
        pdf.close()
    layer = Image.new("RGB", image.size, "white")
    draw = ImageDraw.Draw(layer)
    for number, left, bottom, right, top in boxes:
        if number == page_no:
            draw.rectangle([(left - 3) * SCALE, (height - top - 3) * SCALE,
                            (right + 3) * SCALE, (height - bottom + 3) * SCALE], fill=COLOR)
    return ImageChops.multiply(image, layer)   # 文字の濃さを変えずに色を重ねる
