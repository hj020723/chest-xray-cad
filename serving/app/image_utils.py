import base64
import io

from PIL import Image


class InvalidImageError(ValueError):
    pass


def decode_image(data: bytes) -> Image.Image:
    """Verify a PNG or JPEG upload and decode it as RGB."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("PNG", "JPEG"):
                raise InvalidImageError(
                    f"Unsupported image format: {image.format}. Upload a PNG or JPEG file."
                )
            image.verify()
        # Pillow requires reopening the image after verify().
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    except Image.DecompressionBombError as error:
        raise InvalidImageError("Image dimensions exceed the decoder's safety limit.") from error
    except (OSError, SyntaxError) as error:
        raise InvalidImageError(
            "Could not read the image. Upload a valid PNG or JPEG file."
        ) from error


def to_base64_png(img: Image.Image, *, compress_level: int = -1) -> str:
    """Return a PNG data URI, including the MIME type prefix."""
    png_buffer = io.BytesIO()
    img.save(png_buffer, format="PNG", compress_level=compress_level)
    return "data:image/png;base64," + base64.b64encode(png_buffer.getvalue()).decode()


def overlay_heatmap(image: Image.Image, cam, alpha: float = 0.45) -> Image.Image:
    """Blend a normalized 2D activation map with a 224 × 224 grayscale image."""
    import numpy as np

    base_image = image.convert("L").resize((224, 224)).convert("RGB")
    cam = np.asarray(cam, dtype=np.float32)
    resized_cam = Image.fromarray((np.clip(cam, 0, 1) * 255).astype("uint8")).resize(
        (224, 224), Image.BILINEAR
    )
    intensity = np.asarray(resized_cam, dtype=np.float32) / 255.0
    red = np.clip(intensity * 2, 0, 1)
    green = np.clip(intensity * 2 - 0.5, 0, 1)
    blue = np.clip(1 - intensity * 2, 0, 1) * 0.5
    heatmap_rgb = np.stack([red, green, blue], -1) * 255
    overlay = (1 - alpha) * np.asarray(base_image, dtype=np.float32) + alpha * heatmap_rgb
    return Image.fromarray(overlay.astype("uint8"))
