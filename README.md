# scuti_ocr_tesseract

Tesseract OCR as a library: send one static PNG, JPEG or WebP image and get its
text and a confidence score back, on the CPU. The `tesseract` program is run as
a child process per call, so each call starts its own process and no lock is
needed.

It reads two official English models, `fast` (`tessdata_fast`) and `accurate`
(`tessdata_best`). The caller cuts regions; this library does not lay them out.
English only.

## The tesseract program must be installed

The package calls the `tesseract` binary on the host — it does not ship one.
Install it first (for example `winget install UB-Mannheim.TesseractOCR` on
Windows, and keep the models folder path free of spaces). `Tesseract.load`
raises `RuntimeError` if the program is not found.

## Install

```bash
uv add "scuti-ocr-tesseract @ git+https://github.com/ScutiModelLibraries/scuti_ocr_tesseract.git"
```

## Use

```python
import asyncio
from pathlib import Path

from scuti_ocr_tesseract import DEFAULT_BUILD, Tesseract, download


async def main() -> None:
    folder = Path("models")
    await download(folder, DEFAULT_BUILD)  # models/fast/eng.traineddata

    ocr = await Tesseract.load(folder, DEFAULT_BUILD)
    result = await ocr.recognize(Path("crop.png").read_bytes())
    print(result.text)
    print(result.confidence)


asyncio.run(main())
```

## Limits

One static PNG, JPEG or WebP image, at most 10 MiB and 16,000,000 decoded
pixels, with a 110 s recognition timeout. `download` skips a file that already
exists; `Tesseract.recognize` runs a single Tesseract process each time.

## Errors

- `ValueError` — a bad or oversized image, or an unknown build.
- `FileNotFoundError` — the `eng.traineddata` model file is missing or empty.
- `RuntimeError` — the tesseract program is missing, or a run failed or timed
  out.
