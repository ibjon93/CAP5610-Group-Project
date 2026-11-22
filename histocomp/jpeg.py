"""JPEG encode/decode with an exact byte count.

Why two byte counts?
A JPEG file is a header (quantisation tables, Huffman tables, image size...)
followed by the compressed pixel data (the "payload"). The header is roughly
300-600 bytes no matter how small the image is. For a 64x64 image that alone
is ~0.6-1.2 bpp, which would make JPEG look much worse than it really is.

Our neural methods have the same kind of split: COIN++ shares one base network
across all images and only stores small per-image codes. So we report JPEG both
ways:
  bytes_file    -> the full .jpg file (what you'd save to disk)
  bytes_payload -> only the compressed pixel data (header assumed shared)
"""
import io

import numpy as np
from PIL import Image

# JPEG marker for "Start Of Scan": the compressed pixel data begins after it
_SOS = 0xDA


def payload_size(jpeg_bytes: bytes) -> int:
    """Number of bytes of compressed pixel data in a baseline JPEG file."""
    i = 2  # skip the 2-byte Start Of Image marker (FF D8)
    while i < len(jpeg_bytes):
        # Every header segment starts with 0xFF followed by a marker byte
        if jpeg_bytes[i] != 0xFF:
            raise ValueError(f"Unexpected byte at offset {i}; not a baseline JPEG?")
        marker = jpeg_bytes[i + 1]
        # Next 2 bytes: segment length (includes these 2 bytes, excludes the marker)
        seg_len = int.from_bytes(jpeg_bytes[i + 2:i + 4], "big")
        if marker == _SOS:
            data_start = i + 2 + seg_len
            # Everything after the SOS header except the final End Of Image marker (FF D9)
            return len(jpeg_bytes) - data_start - 2
        i += 2 + seg_len  # jump to the next segment
    raise ValueError("No Start Of Scan marker found")


def jpeg_roundtrip(image: np.ndarray, quality: int):
    """Compress one uint8 (H, W, 3) image as JPEG and decode it again.

    quality: 1 (smallest, worst) .. 95 (largest, best).
    Pillow's default chroma subsampling (4:2:0) is used: colour is stored at
    half resolution, which is what almost every real JPEG does.

    Returns (reconstruction uint8 (H, W, 3), bytes_file, bytes_payload).
    """
    buf = io.BytesIO()
    # optimize=True builds Huffman tables for this image -> smaller file, fairer baseline
    Image.fromarray(image).save(buf, format="JPEG", quality=quality, optimize=True)
    data = buf.getvalue()

    # Decode back to pixels to measure the distortion
    recon = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    return recon, len(data), payload_size(data)
