# FaceForge Studio v3.1 (OnePlus Nord 4 / Snapdragon 7+ Gen 3)

Offline, native Kotlin + Jetpack Compose Android application (`arm64-v8a`, `minSdk 26`, `targetSdk 34`) for photorealistic and stylized face-swapping using ONNX Runtime (`XNNPACK` 4-thread CPU) and hybrid ML Kit + InsightFace SCRFD detection.

## What's Fixed & Upgraded in v3.1
- **Global Error & Status Banner**: Errors, progress spinners, and status updates are now visible across all three tabs (`Forge`, `Identities`, `Models`).
- **Clean ONNX Session Invalidation**: Deleting or re-downloading a model immediately closes and releases its in-memory `OrtSession` so fresh weights load without restarting the app.
- **Dynamic Feather Border Margin**: Contour mask clamping dynamically adapts to `edgeFeatherPx + 8px`, eliminating box-seam clipping at high feather settings (`> 22px`).
- **Scroll-Locking 5-Point Pin Dragging**: Touching a pin locks vertical scrolling immediately so nudging eye/nose/mouth pins never fights the page scroll.
- **Fixed `w600k_r50.onnx` Mirror Order**: Uses the verified `public-data/insightface` mirror first to avoid initial 404 delays.
- **Multi-Photo Manual Source Pinning**: Switch between any photo in your source batch when pinning stylized/animated source faces.
- **Multi-Pass Group Swap Undo & Original Comparison**: Compare multi-face swaps against the untouched original photo and undo individual face passes with one tap.
- **Smart Forge Button & Custom Preset State**: Automatically disables Forge when no face is selected/pinned and clears preset highlights when sliders are customized.

## How to Build via GitHub Actions
1. Replace the files in your local repository folder with the contents of this ZIP (keep your `.git` folder).
2. Commit and push to GitHub (`main` branch).
3. Open the **Actions** tab, wait ~3–4 minutes for **Build FaceForge Nord4 APK** to turn green, and download **`FaceForgeLocal-Nord4`** from **Artifacts**.
