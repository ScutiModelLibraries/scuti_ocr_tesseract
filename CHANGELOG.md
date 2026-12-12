# Changelog

## 0.1.0

The Tesseract OCR service became a library. It loads and runs one model: two
English Tesseract builds (`fast`, `accurate`), each run as a child process per
call. Public calls (`load`, `recognize`, `download`) are async, and errors are
standard (`ValueError` bad input, `FileNotFoundError` missing weights,
`RuntimeError` engine failure). The old service is preserved at git tag
`service-final`.
