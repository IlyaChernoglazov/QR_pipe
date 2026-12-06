---
name: dist
description: Static MSVC release build to dist/windows-x64/qr.exe + sha256 + smoke check
allowed-tools:
  - exec
  - read
---

Static dist build (README/AGENTS.md recipe):

```sh
cd /c/QR_pipe/qr_pipe
RUSTFLAGS="-C target-feature=+crt-static" \
  cargo build --release --target-dir target/dist-static
cp target/dist-static/release/qr.exe dist/windows-x64/qr.exe
sha256sum dist/windows-x64/qr.exe
```

Write `"<lowercase sha256>  qr.exe"` into `dist/windows-x64/qr.exe.sha256`, then smoke check:

```sh
dist/windows-x64/qr.exe mm --help
```

Report the sha256 line and confirm the smoke check passed.
