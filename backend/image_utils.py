"""Upload reading and validation (fixes: size limit + DICOM)."""
from io import BytesIO

import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
SUPPORTED_FORMATS = {"JPEG", "PNG", "TIFF", "BMP"}


async def read_limited(file: UploadFile) -> bytes:
    """Read the upload in chunks and stop as soon as it exceeds the limit."""
    data = bytearray()
    while chunk := await file.read(1024 * 1024):
        data.extend(chunk)
        if len(data) > MAX_FILE_SIZE:
            raise HTTPException(413, f"File too large. Maximum is {MAX_FILE_SIZE // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")
    return bytes(data)


def _is_dicom(data: bytes, filename: str) -> bool:
    return data[128:132] == b"DICM" or filename.lower().endswith(".dcm")


def _load_dicom(data: bytes) -> Image.Image:
    try:
        import pydicom
    except ImportError:
        raise HTTPException(415, "DICOM support is not enabled on this server (install pydicom).")
    try:
        arr = pydicom.dcmread(BytesIO(data)).pixel_array.astype("float32")
    except Exception:
        raise HTTPException(400, "Could not read this DICOM file.")
    if arr.ndim > 2:           # multi-frame / colour: use first frame
        arr = arr[0] if arr.shape[-1] not in (3, 4) else arr
    rng = float(arr.max() - arr.min())
    arr = (arr - arr.min()) / rng if rng else np.zeros_like(arr)
    # NOTE: this 8-bit conversion is only a generic view. Each model's own
    # preprocessing decides what it really needs (windowing, bit depth...).
    return Image.fromarray((arr * 255).astype("uint8")).convert("RGB")


def load_image(data: bytes, filename: str) -> Image.Image:
    if _is_dicom(data, filename):
        return _load_dicom(data)
    try:
        with Image.open(BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()
        if fmt not in SUPPORTED_FORMATS:
            raise HTTPException(415, f"Unsupported image format: {fmt}. Use JPG, PNG or TIFF.")
        img = Image.open(BytesIO(data))
        img.load()
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise HTTPException(400, "File is not a valid image.")
