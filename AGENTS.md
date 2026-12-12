# scuti_ocr_tesseract

Tesseract OCR as a library. It loads and runs one model: two English Tesseract
builds (`fast`, `accurate`), each run as a child process per call. No web
server, admin page, tokens, settings files or Docker. Other projects install it
with `uv add scuti-ocr-tesseract` and call it.

## Layout
- `pyproject.toml` — hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src layout, dependencies `pillow`, `pytesseract`, `httpx`.
- `src/scuti_ocr_tesseract/__init__.py` — re-exports the public names (`BUILDS`, `DEFAULT_BUILD`, `OcrResult`, `Tesseract`, `download`).
- `src/scuti_ocr_tesseract/ocr.py` — the code: `OcrResult`, `Tesseract`, `download` and the child-process limits (10 MiB, 16,000,000 pixels, single static PNG/JPEG/WEBP, 110 s timeout).

## Rules
- Follow `AI/ModelLibraries/_RULES.md`. The git remote and tags keep the old service's name; the service is at tag `service-final`.
- Public calls (`load`, `recognize`, `download`) are `async`; blocking work runs with `asyncio.to_thread`. No lock guards `recognize`: each call starts its own Tesseract process.
- Import the heavy packages (`pytesseract`, `PIL`) inside functions so importing the library stays fast.
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing or empty `eng.traineddata`, `RuntimeError` a missing tesseract program or a failed/timed-out run. Messages hold no secrets and chain the cause.
- The `tesseract` program must be installed on the host; the package never ships one.
