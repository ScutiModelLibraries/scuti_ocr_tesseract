"""scuti_ocr_tesseract — Tesseract OCR as a library.

One static PNG, JPEG or WebP image in; the recognized text and a confidence
score out. Runs the `tesseract` program as a child process per call, so the
program must be installed on the host.

Example:

    import asyncio

    from scuti_ocr_tesseract import DEFAULT_BUILD, Tesseract, download

    async def main() -> None:
        await download("models", DEFAULT_BUILD)
        ocr = await Tesseract.load("models", DEFAULT_BUILD)
        result = await ocr.recognize(open("crop.png", "rb").read())
        print(result.text, result.confidence)

    asyncio.run(main())
"""

from .ocr import BUILDS, DEFAULT_BUILD, OcrResult, Tesseract, download

__all__ = ["BUILDS", "DEFAULT_BUILD", "OcrResult", "Tesseract", "download"]
