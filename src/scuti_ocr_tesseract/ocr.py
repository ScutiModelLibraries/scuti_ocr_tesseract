"""Tesseract OCR run as a child process per image: one static image in, text and confidence out.

Two English builds, `fast` (tessdata_fast) and `accurate` (tessdata_best), each its own tessdata folder under the
models folder. Recognition runs the `tesseract` program (`--oem 1`, the LSTM engine) as a child process per call, so
no lock is needed: each call starts its own process and never changes the process environment. The program must be
installed on the host (for example `winget install UB-Mannheim.TesseractOCR` on Windows). English only; one static
PNG, JPEG or WebP per call.
"""

from __future__ import annotations

import asyncio
import io
import math
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import httpx

BUILDS = ("fast", "accurate")
DEFAULT_BUILD = "fast"

# The Tesseract child-process limits, kept from the service worker.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
TIMEOUT_SECONDS = 110

# Official English models, one pinned download per build.
_URLS = {
    "fast": "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata",
    "accurate": "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/eng.traineddata",
}
_DOWNLOAD_TIMEOUT = 300.0  # a long read timeout for the model download, in seconds
_CHUNK = 256 * 1024


@dataclass(frozen=True)
class OcrResult:
    """The recognized text and the average confidence of the non-empty words (0 to 100), or None when there is none."""

    text: str
    confidence: float | None


def _summarize_words(data: dict) -> tuple[str, float | None]:
    """Preserve line breaks and average the confidence of the valid, non-empty words (0 to 100)."""
    lines: list[str] = []
    words: list[str] = []
    previous_line = None
    score_total = 0.0
    word_count = 0
    for index, value in enumerate(data["text"]):
        word = value.strip()
        if data["level"][index] != 5 or not word:
            continue
        score = float(data["conf"][index])
        if not math.isfinite(score) or not 0 <= score <= 100:
            continue
        line = tuple(data[key][index] for key in ("page_num", "block_num", "par_num", "line_num"))
        if previous_line is not None and line != previous_line:
            lines.append(" ".join(words))
            words = []
        words.append(word)
        previous_line = line
        score_total += score
        word_count += 1
    if words:
        lines.append(" ".join(words))
    return "\n".join(lines), score_total / word_count if word_count else None


def _check_weights(directory: Path) -> None:
    """The selected build has a readable, non-empty English model file.

    A missing or empty `eng.traineddata` is a FileNotFoundError.
    """
    path = directory / "eng.traineddata"
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise FileNotFoundError("The Tesseract English model file is missing") from exc
    if size == 0:
        raise FileNotFoundError("The Tesseract English model file is empty")


async def download(
    folder: str | os.PathLike, build: str = DEFAULT_BUILD, *, client: "httpx.AsyncClient | None" = None,
) -> Path:
    """Download the `build` English model into `folder/<build>/eng.traineddata`.

    Skips files that already exist. A build outside BUILDS is a ValueError; an HTTP or connection error is a
    RuntimeError. Returns `Path(folder)`.
    """
    import httpx

    if build not in BUILDS:
        raise ValueError(f"build must be one of {', '.join(BUILDS)}")
    folder = Path(folder)
    target_dir = folder / build
    target = target_dir / "eng.traineddata"
    if target.is_file():
        return folder
    part = target_dir / "eng.traineddata.part"

    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(follow_redirects=True)
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        async with client.stream(
            "GET", _URLS[build], follow_redirects=True, timeout=httpx.Timeout(_DOWNLOAD_TIMEOUT, connect=30.0),
        ) as response:
            response.raise_for_status()
            loop = asyncio.get_running_loop()
            with part.open("wb") as out:
                async for chunk in response.aiter_bytes(_CHUNK):
                    await loop.run_in_executor(None, out.write, chunk)  # keep file writes off the event loop
        os.replace(part, target)
    except httpx.HTTPError as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download the {build} Tesseract model") from exc
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Could not save the {build} Tesseract model") from exc
    finally:
        if own_client:
            await client.aclose()
    return folder


class Tesseract:
    """One active tessdata directory. Each call starts its own Tesseract process, so no lock guards it."""

    def __init__(self, directory: Path, command: str) -> None:
        self._directory = directory
        self._command = command

    @classmethod
    async def load(cls, folder: str | os.PathLike, build: str = DEFAULT_BUILD) -> "Tesseract":
        """Load the `build` weights from `folder/<build>/` and check the tesseract program is installed.

        A missing or empty model file is a FileNotFoundError; a missing tesseract program is a RuntimeError.
        """
        if build not in BUILDS:
            raise ValueError(f"build must be one of {', '.join(BUILDS)}")
        directory = Path(folder) / build
        await asyncio.to_thread(_check_weights, directory)
        command = shutil.which("tesseract")
        if command is None:
            raise RuntimeError("The tesseract program is not installed")
        return cls(directory, command)

    async def recognize(self, image: bytes) -> OcrResult:
        """Recognize one static PNG, JPEG or WebP image and return its text and confidence.

        A bad or oversized image is a ValueError; a failed or timed-out Tesseract run is a RuntimeError.
        """
        if len(image) > MAX_UPLOAD_BYTES:
            raise ValueError(f"The image exceeds {MAX_UPLOAD_BYTES // 1024 // 1024} MiB")
        text, confidence = await asyncio.to_thread(_recognize, image, self._directory, self._command)
        return OcrResult(text=text, confidence=confidence)


def _config_path(directory: Path) -> str:
    """The folder as pytesseract's config string needs it on this system."""
    if sys.platform != "win32":
        return shlex.quote(str(directory))
    # shortcut: pytesseract keeps quote marks on Windows, so a folder with spaces cannot be passed;
    # run the tesseract program directly if that is ever needed.
    if any(char.isspace() for char in str(directory)):
        raise RuntimeError("On Windows the Tesseract model folder path must not contain spaces")
    return directory.as_posix()


def _recognize(data: bytes, directory: Path, command: str) -> tuple[str, float | None]:
    """Decode one static image and run Tesseract against the selected tessdata directory."""
    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = command
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"The image exceeds {MAX_PIXELS:,} pixels")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Send one static PNG, JPEG or WebP image")
            image.load()
            try:
                words = pytesseract.image_to_data(
                    image,
                    lang="eng",
                    config=f"--oem 1 --tessdata-dir {_config_path(directory)}",
                    output_type=pytesseract.Output.DICT,
                    timeout=TIMEOUT_SECONDS,
                )
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError("Tesseract recognition failed or timed out") from exc
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Send a valid PNG, JPEG or WebP image") from exc
    return _summarize_words(words)
