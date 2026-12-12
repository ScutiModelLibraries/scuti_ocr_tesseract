import asyncio
import sys
import types

import httpx
import pytest


def _handler(request):
    if request.url.host != "cdn.test":
        return httpx.Response(302, headers={"location": "https://cdn.test" + request.url.path})
    return httpx.Response(200, content=b"weights")


@pytest.fixture
def hub(monkeypatch):
    """Every AsyncClient, the library's own or the caller's, talks to the fake hub."""
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **kw: real(*a, transport=httpx.MockTransport(_handler), **kw))


def check_download(download, build, expected, folder):
    async def go():
        await download(folder / "own", build)
        async with httpx.AsyncClient() as client:
            await download(folder / "passed", build, client=client)

    asyncio.run(go())
    for root in ("own", "passed"):
        for name in expected:
            assert (folder / root / name).read_bytes() == b"weights"
    assert not list(folder.rglob("*.part"))
    with pytest.raises(ValueError):
        asyncio.run(download(folder, "../nope"))

import io
import shlex

import pytesseract
from PIL import Image

from scuti_ocr_tesseract import Tesseract, download, ocr


def test_download(hub, tmp_path):
    check_download(download, "fast", ["fast/eng.traineddata"], tmp_path)


def test_recognize(monkeypatch, hub, tmp_path):
    seen = {}

    def image_to_data(image, **kw):
        seen.update(kw)
        return {"text": ["", "Hi", "there", "next"], "level": [4, 5, 5, 5], "conf": [-1, 90, 80, 70],
                "page_num": [1] * 4, "block_num": [1] * 4, "par_num": [1] * 4, "line_num": [1, 1, 1, 2]}

    monkeypatch.setattr(pytesseract, "image_to_data", image_to_data)
    monkeypatch.setattr(ocr.shutil, "which", lambda name: "tesseract")
    png = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(png, "PNG")

    async def go():
        with pytest.raises(FileNotFoundError):
            await Tesseract.load(tmp_path)
        await download(tmp_path)
        engine = await Tesseract.load(tmp_path)
        result = await engine.recognize(png.getvalue())
        assert result.text == "Hi there\nnext" and result.confidence == 80
        # what pytesseract will pass to the program must be the real folder, with no quote marks
        args = shlex.split(seen["config"], posix=sys.platform != "win32")
        assert args[args.index("--tessdata-dir") + 1].replace("\\", "/") == (tmp_path / "fast").as_posix()
        for bad in (b"not an image", b"x" * (10 * 1024 * 1024 + 1)):
            with pytest.raises(ValueError):
                await engine.recognize(bad)

    asyncio.run(go())
