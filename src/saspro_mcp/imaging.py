"""Read an image for inspection: statistics and a small preview. No processing happens here."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

from .models import ChannelStats, ImageInfo

FITS_EXTS = {".fits", ".fit", ".fts"}
HEADER_KEYS = (
    "OBJECT", "INSTRUME", "TELESCOP", "FILTER", "EXPTIME", "EXPOSURE", "GAIN", "FOCALLEN",
    "XPIXSZ", "XBINNING", "BAYERPAT", "DATE-OBS", "RA", "DEC", "OBJCTRA", "OBJCTDEC",
)  # fmt: skip
LINEAR_MEDIAN = 0.1


def load(path: Path) -> tuple[np.ndarray, dict[str, Any] | None]:
    """The image as float32 HxW or HxWx3 scaled to 0..1, and the FITS header if there is one."""
    ext = path.suffix.lower()
    header: dict[str, Any] | None = None
    if ext in FITS_EXTS:
        from astropy.io import fits

        with fits.open(path, memmap=False) as hdul:
            hdu = next(h for h in hdul if h.data is not None)
            data = np.asarray(hdu.data)
            header = dict(hdu.header)
        if data.ndim == 3 and data.shape[0] in (1, 3):
            data = np.moveaxis(data, 0, -1)
    elif ext in {".tif", ".tiff"}:
        import tifffile

        data = tifffile.imread(path)
    else:
        from PIL import Image

        data = np.asarray(Image.open(path))
    if data.ndim == 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 3 and data.shape[-1] == 4:
        data = data[..., :3]
    if data.ndim not in (2, 3):
        raise ValueError(f"not a 2-D image: shape {data.shape}")
    integer = np.issubdtype(data.dtype, np.integer)
    scale = float(np.iinfo(data.dtype).max) if integer else 1.0
    arr = data.astype(np.float32) / scale
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), header


def info(path: Path) -> ImageInfo:
    arr, header = load(path)
    planes = [arr] if arr.ndim == 2 else [arr[..., c] for c in range(arr.shape[-1])]
    stats = [
        ChannelStats(
            min=float(p.min()), max=float(p.max()), median=float(np.median(p)), mean=float(p.mean())
        )
        for p in planes
    ]
    kept: dict[str, Any] = {}
    solved: bool | None = None
    if header is not None:
        kept = {k: _plain(header[k]) for k in HEADER_KEYS if k in header}
        solved = "CRVAL1" in header and ("CD1_1" in header or "CDELT1" in header)
    return ImageInfo(
        path=str(path),
        width=arr.shape[1],
        height=arr.shape[0],
        channels=len(planes),
        dtype="float32 (0..1)",
        stats=stats,
        looks_linear=float(np.median(arr)) < LINEAR_MEDIAN,
        plate_solved=solved,
        header=kept,
    )


def preview_jpeg(path: Path, max_size: int, stretch: bool | None) -> bytes:
    """A JPEG no larger than max_size on its long side.

    stretch=None stretches for display only when the image looks linear; the file is not
    changed, and a stretched preview says nothing about how the saved pixels will look.
    """
    from PIL import Image

    arr, _ = load(path)
    if stretch or (stretch is None and float(np.median(arr)) < LINEAR_MEDIAN):
        arr = _display_stretch(arr)
    img = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _display_stretch(arr: np.ndarray, target: float = 0.2) -> np.ndarray:
    """Linked midtone stretch: one black point and one midtone for all channels."""
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    black = max(float(arr.min()), med - 2.8 * 1.4826 * mad)
    x = np.clip((arr - black) / max(1.0 - black, 1e-6), 0.0, 1.0)
    m = float(np.median(x))
    if m <= 0.0 or m >= 1.0:
        return x
    mid = m * (target - 1.0) / (2.0 * m * target - m - target)  # midtone that maps m -> target
    return ((mid - 1.0) * x) / ((2.0 * mid - 1.0) * x - mid)


def _plain(value: Any) -> Any:
    return value if isinstance(value, (str, int, float, bool)) else str(value)
