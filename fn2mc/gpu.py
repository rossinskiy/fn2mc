"""Local Windows GPU capture through the OpenGL MediaPipe delegate in WSL2."""

from pathlib import Path
from queue import Empty, Queue
import os
import struct
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Thread
from zipfile import ZipFile

import numpy as np

from .bootstrap import BASE, CACHE, download, model_path
from .pose import Detection, MediaPipeBackend

WSL_ENV = CACHE / "gpu-wsl"
READY = WSL_ENV / "verified-renderer.txt"
WSL_PYTHON = WSL_ENV / "bin" / "python"
WSL_ACCELERATOR = "mediapipe-0.10.21-wsl-d3d12-v1"
UV_URL = ("https://files.pythonhosted.org/packages/6a/57/12a67c569e69b71508ad669adad266221f0b1d374be88eaf60109f551354/"
          "uv-0.9.30-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl")
UV_SHA256 = "4366dd740ac9ad3ec50a58868a955b032493bb7d7e6ed368289e6ced8bbc70f3"
FRAME = struct.Struct("<III")
DETECTION_BYTES = 33 * 6 * 4


class GPUUnavailable(RuntimeError):
    pass


def wsl_path(path):
    return path.relative_to(BASE).as_posix()


class WslPoseBackend:
    device = "GPU (WSL2)"
    notice = ""

    def __init__(self, model, people, *, verify_setup=False):
        if not verify_setup and not READY.is_file():
            raise GPUUnavailable("Run setup-gpu.bat once to enable GPU capture in the default WSL2 distribution.")
        self.log = TemporaryFile()
        self.process = None
        try:
            self.process = subprocess.Popen(
                ["wsl.exe", "--exec", "env", "GALLIUM_DRIVER=d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA",
                 wsl_path(WSL_PYTHON), "-m", "fn2mc.gpu", "worker", wsl_path(model), str(people)],
                cwd=BASE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            ready = Queue(maxsize=1)
            Thread(target=lambda: ready.put(self.process.stdout.readline()), daemon=True).start()
            try:
                status = ready.get(timeout=35)
            except Empty:
                raise GPUUnavailable("WSL2 GPU startup timed out. Check WSL2 and its graphics support.") from None
            diagnostics = self.diagnostics()
            if status != b"ready\n":
                raise GPUUnavailable(f"WSL2 GPU startup failed. {diagnostics.splitlines()[-1] if diagnostics else 'Run setup-gpu.bat again.'}")
            renderer = next((line.split("renderer: ", 1)[1] for line in diagnostics.splitlines()
                             if "renderer: D3D12 (" in line), None)
            if (not renderer or any(word in renderer.lower() for word in ("software", "basic render", "warp"))
                    or "Created TensorFlow Lite delegate for GPU" not in diagnostics):
                raise GPUUnavailable("WSL2 did not initialize a hardware D3D12 renderer and the MediaPipe GPU delegate.")
            self.renderer = renderer
        except OSError as error:
            self.close()
            raise GPUUnavailable(f"Could not start the WSL2 GPU worker. {error}") from error
        except BaseException:
            self.close()
            raise

    def diagnostics(self):
        self.log.seek(0)
        return self.log.read().decode("utf-8", errors="replace").strip()

    def detect(self, rgb, milliseconds):
        h, w = rgb.shape[:2]
        try:
            self.process.stdin.write(FRAME.pack(h, w, milliseconds))
            self.process.stdin.write(memoryview(np.ascontiguousarray(rgb)).cast("B"))
            self.process.stdin.flush()
            count = self.process.stdout.read(1)
            if count and count[0] <= 4:
                raw = self.process.stdout.read(count[0] * DETECTION_BYTES)
                if len(raw) == count[0] * DETECTION_BYTES:
                    data = np.frombuffer(raw, dtype="<f4").reshape(count[0], 33, 6)
                    return [Detection(pose[:, :2], pose[:, 2:5], pose[:, 5]) for pose in data]
        except OSError:
            pass
        diagnostics = self.diagnostics()
        raise GPUUnavailable(f"WSL2 GPU capture stopped. {diagnostics.splitlines()[-1] if diagnostics else 'Check the graphics driver.'}")

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
        self.log.close()


def run_worker(model, people):
    capture = MediaPipeBackend(model, people, gpu=True)
    source, output = sys.stdin.buffer, sys.stdout.buffer
    try:
        # Initialize the graph and force the detector delegate to run. Source
        # timestamps are incremented to leave timestamp zero for this probe.
        capture.detect(np.zeros((224, 224, 3), dtype=np.uint8), 0)
        output.write(b"ready\n")
        output.flush()
        while header := source.read(FRAME.size):
            h, w, milliseconds = FRAME.unpack(header)
            raw = source.read(h * w * 3)
            if len(raw) != h * w * 3:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            poses = capture.detect(frame, milliseconds + 1)
            output.write(bytes([len(poses)]))
            for pose in poses:
                data = np.column_stack((pose.image, pose.world, pose.confidence))
                output.write(data.astype("<f4", copy=False).tobytes())
            output.flush()
    finally:
        capture.close()


def setup_gpu():
    if os.name != "nt":
        raise GPUUnavailable("This installer is for Windows with a WSL2 Linux distribution.")
    try:
        kernel = subprocess.check_output(["wsl.exe", "--exec", "uname", "-r"], cwd=BASE, timeout=25).lower()
    except (OSError, subprocess.SubprocessError) as error:
        raise GPUUnavailable("Install or start a WSL2 Linux distribution before running setup-gpu.bat.") from error
    if b"wsl2" not in kernel:
        raise GPUUnavailable("The default Linux distribution must run on WSL2.")
    print("Installing MediaPipe 0.10.21 in the project GPU environment.", flush=True)
    wheel = download(UV_URL, CACHE / "uv-linux.whl", UV_SHA256)
    uv = CACHE / "uv-gpu-linux"
    if not uv.exists():
        with ZipFile(wheel) as zip_file:
            entry = next(name for name in zip_file.namelist() if name.endswith("/scripts/uv"))
            uv.write_bytes(zip_file.read(entry))
    command = ["wsl.exe", "--exec", wsl_path(uv)]
    try:
        if not (WSL_ENV / "pyvenv.cfg").is_file():
            subprocess.run([*command, "venv", "--python", "3.11", wsl_path(WSL_ENV)], cwd=BASE, check=True)
        subprocess.run([*command, "pip", "install", "--link-mode", "copy", "--python", wsl_path(WSL_PYTHON),
                        "mediapipe==0.10.21"], cwd=BASE, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise GPUUnavailable("Could not install the MediaPipe runtime in WSL2. See the error above.") from error
    backend = WslPoseBackend(model_path("Heavy"), 1, verify_setup=True)
    try:
        READY.write_text(backend.renderer, encoding="utf-8")
        print(f"GPU ready · {backend.renderer}")
    finally:
        backend.close()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "worker":
        run_worker(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        try:
            setup_gpu()
        except (GPUUnavailable, OSError) as error:
            print(error, file=sys.stderr)
            sys.exit(1)
