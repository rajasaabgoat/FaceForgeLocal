import urllib.request
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

EMAP_OUT = Path("app/src/main/assets/emap.bin")
TEMP_ONNX = Path("temp_inswapper.onnx")

MIRRORS = [
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
    "https://huggingface.co/ModelsLab/inswapper/resolve/main/inswapper_128.onnx",
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
]

def download_inswapper() -> None:
    last_err = None
    for url in MIRRORS:
        try:
            print(f"[emap] Trying mirror: {url}", flush=True)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 FaceForgeBuildBot/3.1"}
            )
            with urllib.request.urlopen(req, timeout=180) as resp, open(TEMP_ONNX, "wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if TEMP_ONNX.exists() and TEMP_ONNX.stat().st_size > 100_000_000:
                print(f"[emap] Downloaded {TEMP_ONNX.stat().st_size / (1024*1024):.1f} MB", flush=True)
                return
        except Exception as e:
            print(f"[emap] Mirror failed: {e}", flush=True)
            last_err = e
    raise RuntimeError(f"All mirrors failed to download inswapper_128.onnx: {last_err}")

def main() -> None:
    download_inswapper()
    try:
        model = onnx.load(str(TEMP_ONNX))
        emap_arr = None
        for init in model.graph.initializer:
            if init.name == "emap" or list(init.dims) == [512, 512]:
                candidate = numpy_helper.to_array(init).astype(np.float32)
                if candidate.shape == (512, 512):
                    emap_arr = candidate
                    print(f"[emap] Found initializer '{init.name}' with shape {candidate.shape}", flush=True)
                    break

        if emap_arr is None:
            for node in model.graph.node:
                if node.op_type == "Constant":
                    for attr in node.attribute:
                        if attr.name == "value" and list(attr.t.dims) == [512, 512]:
                            candidate = numpy_helper.to_array(attr.t).astype(np.float32)
                            if candidate.shape == (512, 512):
                                emap_arr = candidate
                                print(f"[emap] Found Constant node '{node.name}'", flush=True)
                                break
                if emap_arr is not None:
                    break

        if emap_arr is None:
            raise RuntimeError("Could not locate 512x512 emap matrix in inswapper_128.onnx")

        if np.isnan(emap_arr).any() or np.isinf(emap_arr).any():
            raise ValueError("Extracted emap matrix contains NaN or Inf values")

        raw = np.ascontiguousarray(emap_arr, dtype="<f4").tobytes()
        assert len(raw) == 1048576, f"Expected 1,048,576 bytes, got {len(raw)}"

        EMAP_OUT.parent.mkdir(parents=True, exist_ok=True)
        EMAP_OUT.write_bytes(raw)
        print(f"[emap] Successfully saved verified {EMAP_OUT} ({len(raw):,} bytes)", flush=True)
    finally:
        if TEMP_ONNX.exists():
            TEMP_ONNX.unlink()
            print("[emap] Cleaned up temporary ONNX file.", flush=True)

if __name__ == "__main__":
    main()
