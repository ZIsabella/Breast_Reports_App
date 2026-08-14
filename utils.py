# utils.py

import io
from pathlib import Path
from typing import Any, List, Optional, Union

import numpy as np
from PIL import Image as PILImage, ImageOps, UnidentifiedImageError
from pydicom import dcmread
from pydicom.errors import InvalidDicomError
from markdown import markdown as md_to_html
from xhtml2pdf import pisa


SUPPORTED_IMAGE_EXT = [
    "jpg",
    "jpeg",
    "png",
    "bmp",
    "tiff",
    "tif",
    "webp",
    "gif",
]

SUPPORTED_DICOM_EXT = [
    "dcm",
    "dicom",
    "dic",
]


FileLike = Union[str, Path, io.BytesIO, Any]


def _get_filename(file_like: Any) -> str:
    """Returns the filename of a path or uploaded file object."""
    if isinstance(file_like, (str, Path)):
        return str(file_like)

    return str(getattr(file_like, "name", "") or "")


def _is_dicom_name(filename: str) -> bool:
    """Checks whether the filename has a known DICOM extension."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    return suffix in SUPPORTED_DICOM_EXT


def _read_file_bytes(file_like: Any) -> bytes:
    """
    Reads all bytes from a path, Streamlit UploadedFile, or file-like object.

    The original cursor position is restored when possible.
    """
    if isinstance(file_like, (str, Path)):
        return Path(file_like).read_bytes()

    if hasattr(file_like, "getvalue"):
        try:
            return bytes(file_like.getvalue())
        except Exception:
            pass

    original_position: Optional[int] = None

    try:
        original_position = file_like.tell()
    except Exception:
        original_position = None

    try:
        file_like.seek(0)
        data = file_like.read()
        return bytes(data)
    finally:
        if original_position is not None:
            try:
                file_like.seek(original_position)
            except Exception:
                pass


def _as_bytes_io(file_like: Any) -> io.BytesIO:
    """Converts any supported input into a BytesIO object."""
    return io.BytesIO(_read_file_bytes(file_like))


def is_dicom_content(file_like: Any) -> bool:
    """
    Detects DICOM using file content rather than filename extension.

    Detection is performed using:
    1. The standard DICOM magic bytes DICM at offset 128.
    2. A pydicom read for files without a standard preamble.
    """
    try:
        data = _read_file_bytes(file_like)
    except Exception:
        return False

    if len(data) >= 132 and data[128:132] == b"DICM":
        return True

    if not data:
        return False

    try:
        dcmread(
            io.BytesIO(data),
            stop_before_pixels=True,
            force=False,
        )
        return True
    except Exception:
        pass

    return False


def is_standard_image_content(file_like: Any) -> bool:
    """
    Checks whether the content is a readable standard image.

    This allows images without extensions to be accepted.
    """
    try:
        data = _read_file_bytes(file_like)
        if not data:
            return False

        with PILImage.open(io.BytesIO(data)) as image:
            image.verify()

        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False
    except Exception:
        return False


def is_supported_content(file_like: Any) -> bool:
    """
    Returns True if the input is either a valid DICOM or a valid standard image.
    """
    return is_dicom_content(file_like) or is_standard_image_content(file_like)


def load_dicom_dataset(file_like: Any):
    """
    Reads a DICOM dataset, including DICOM files without a standard preamble.
    """
    data = _read_file_bytes(file_like)

    try:
        return dcmread(io.BytesIO(data), force=False)
    except InvalidDicomError:
        return dcmread(io.BytesIO(data), force=True)


def _first_value(value: Any) -> Any:
    """Returns the first item of a multi-valued DICOM attribute."""
    if value is None:
        return None

    if isinstance(value, (list, tuple)):
        return value[0] if value else None

    try:
        if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
            return value[0]
    except Exception:
        pass

    return value


def _get_window(dataset: Any, array: np.ndarray):
    """Returns a usable DICOM window center and width."""
    try:
        center_value = _first_value(getattr(dataset, "WindowCenter", None))
        width_value = _first_value(getattr(dataset, "WindowWidth", None))

        if center_value is not None and width_value is not None:
            center = float(center_value)
            width = float(width_value)

            if width > 0:
                return center - width / 2, center + width / 2
    except Exception:
        pass

    finite_values = array[np.isfinite(array)]

    if finite_values.size == 0:
        return 0.0, 1.0

    low = float(np.percentile(finite_values, 1))
    high = float(np.percentile(finite_values, 99))

    if high <= low:
        low = float(np.min(finite_values))
        high = float(np.max(finite_values))

    if high <= low:
        high = low + 1.0

    return low, high


def _dicom_array_to_image(dataset: Any) -> PILImage.Image:
    """Converts DICOM pixel data into an RGB PIL image."""
    if not hasattr(dataset, "PixelData"):
        raise ValueError(
            "The DICOM file does not contain PixelData. "
            "It may be a metadata-only DICOM file."
        )

    try:
        array = np.asarray(dataset.pixel_array)
    except Exception as error:
        raise ValueError(
            "DICOM pixel data could not be decoded. "
            "For compressed DICOM files install compatible codecs, "
            "for example pylibjpeg, pylibjpeg-libjpeg, or pylibjpeg-openjpeg. "
            f"Details: {error}"
        ) from error

    if array.size == 0:
        raise ValueError("DICOM pixel data is empty.")

    number_of_frames = getattr(dataset, "NumberOfFrames", None)

    try:
        if number_of_frames is not None and int(number_of_frames) > 1:
            if array.ndim >= 3:
                array = array[0]
    except Exception:
        pass

    if array.ndim > 3:
        array = array[0]

    slope = _first_value(getattr(dataset, "RescaleSlope", 1))
    intercept = _first_value(getattr(dataset, "RescaleIntercept", 0))

    try:
        slope = float(slope or 1)
    except Exception:
        slope = 1.0

    try:
        intercept = float(intercept or 0)
    except Exception:
        intercept = 0.0

    array = array.astype(np.float32) * slope + intercept

    if array.ndim == 3 and array.shape[-1] in (3, 4):
        # RGB / RGBA DICOM: normalize channel-wise percentiles.
        finite = array[np.isfinite(array)]

        if finite.size == 0:
            array = np.zeros_like(array)
        else:
            low = float(np.percentile(finite, 1))
            high = float(np.percentile(finite, 99))

            if high <= low:
                high = low + 1.0

            array = np.clip(array, low, high)
            array = (array - low) / (high - low) * 255.0

        array = np.nan_to_num(array, nan=0.0)
        array = np.clip(array, 0, 255).astype(np.uint8)

        image = PILImage.fromarray(array)

        if image.mode in ("RGBA", "LA"):
            image = image.convert("RGB")

        return image.convert("RGB")

    # Grayscale DICOM: collapse extra dims and apply windowing.
    while array.ndim > 2:
        array = array[0]

    low, high = _get_window(dataset, array)

    array = np.nan_to_num(array, nan=low)
    array = np.clip(array, low, high)
    array = (array - low) / max(high - low, 1e-6) * 255.0
    array = np.clip(array, 0, 255).astype(np.uint8)

    photometric = str(getattr(dataset, "PhotometricInterpretation", "")).upper()

    if photometric == "MONOCHROME1":
        array = 255 - array

    return PILImage.fromarray(array, mode="L").convert("RGB")


def load_image_from_file(file_like: Any) -> PILImage.Image:
    """
    Loads a standard image or DICOM file and returns a PIL RGB image.

    The file can have a valid extension or no extension at all.
    """
    filename = _get_filename(file_like)

    data = _read_file_bytes(file_like)

    if _is_dicom_name(filename) or is_dicom_content(io.BytesIO(data)):
        dataset = load_dicom_dataset(io.BytesIO(data))
        return _dicom_array_to_image(dataset)

    try:
        image = PILImage.open(io.BytesIO(data))
        image.load()
        image = ImageOps.exif_transpose(image)

        if getattr(image, "is_animated", False):
            try:
                image.seek(0)
            except Exception:
                pass

        return image.convert("RGB")
    except Exception as error:
        raise ValueError(
            f"Unsupported or unreadable image file: {filename or 'unnamed file'}"
        ) from error


def resize_if_larger(
    image: PILImage.Image,
    max_width: int,
) -> PILImage.Image:
    """Resizes an image while preserving its aspect ratio."""
    if max_width <= 0:
        raise ValueError("max_width must be greater than zero.")

    if image.width <= max_width:
        return image

    scale = max_width / image.width
    new_height = max(1, int(image.height * scale))

    return image.resize(
        (max_width, new_height),
        PILImage.Resampling.LANCZOS,
    )


def generate_pdf_report(markdown_content: str) -> bytes:
    """Converts Markdown content into a PDF using xhtml2pdf."""
    body_html = md_to_html(
        markdown_content or "",
        extensions=["tables", "fenced_code"],
    )

    css_styles = """
    @page {
        size: A4;
        margin: 2cm;
    }

    body {
        font-family: Helvetica, Arial, sans-serif;
        font-size: 11px;
        line-height: 1.5;
        color: #1f1f1f;
        text-align: justify;
    }

    h1 {
        color: #0B5AA8;
        border-bottom: 2px solid #0B5AA8;
        padding-bottom: 5px;
        font-size: 16px;
        text-align: left;
    }

    h2 {
        color: #0B5AA8;
        font-size: 14px;
        margin-top: 14px;
        text-align: left;
    }

    h3 {
        color: #333333;
        font-size: 12px;
        text-align: left;
    }

    p {
        text-align: justify;
    }

    table {
        width: 100%;
        border-collapse: collapse;
        margin: 10px 0;
    }

    th, td {
        border: 1px solid #cccccc;
        padding: 5px;
        text-align: left;
    }

    th {
        background-color: #eaf2fb;
    }

    blockquote {
        border-left: 4px solid #0B5AA8;
        padding: 5px 12px;
        margin: 8px 0;
        color: #444444;
        background-color: #f6f9fd;
        text-align: justify;
    }

    code {
        background-color: #f0f0f0;
        padding: 0 4px;
        font-size: 9pt;
    }

    pre {
        background-color: #f7f7f7;
        padding: 8px;
    }

    .footer {
        margin-top: 25px;
        padding-top: 6px;
        border-top: 1px solid #888888;
        color: #888888;
        text-align: center;
        font-size: 9pt;
    }
    """

    html_document = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>{css_styles}</style>
    </head>
    <body>
        {body_html}
    </body>
    </html>
    """

    result = io.BytesIO()

    status = pisa.CreatePDF(
        src=html_document,
        dest=result,
        encoding="utf-8",
    )

    if status.err:
        raise RuntimeError(
            "PDF report generation failed "
            f"(err={status.err})."
        )

    return result.getvalue()
