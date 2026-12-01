"""Install pinned public models and the released Minecraft 26.3 serializers."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

BASE = Path(__file__).resolve().parents[1]
CACHE = BASE / ".cache"
MODELS = {
    "Heavy": "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
    "Full": "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad",
    "Lite": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
}
JAVA_DIR = CACHE / "java"
SOURCE = BASE / "bridge" / "Bridge.java"
MODS = {
    "emotecraft.jar": (
        "https://cdn.modrinth.com/data/pZ2wrerK/versions/TYkuVa5C/emotecraft-for-MC26.3-3.5.0-b.build.179.jar",
        "46e281d928c9806c06b73eb4185a185ff085a8dfa42c974c98b4251f7b12c8c8",
    ),
    "pal.jar": (
        "https://cdn.modrinth.com/data/ha1mEyJS/versions/lQIjpkZc/PlayerAnimationLibMerged-1.2.9%2Bmc.26.3.jar",
        "4e9e78a1607223342566978b9c3522172879d1aa08412a6c3072468a60c57035",
    ),
}
LIBRARIES = (
    "com/google/code/gson/gson/2.14.0/gson-2.14.0.jar",
    "io/netty/netty-buffer/4.2.16.Final/netty-buffer-4.2.16.Final.jar",
    "io/netty/netty-common/4.2.16.Final/netty-common-4.2.16.Final.jar",
    "it/unimi/dsi/fastutil/8.5.18/fastutil-8.5.18.jar",
    "org/joml/joml/1.10.9/joml-1.10.9.jar",
    "org/slf4j/slf4j-api/2.0.17/slf4j-api-2.0.17.jar",
    "org/apache/commons/commons-lang3/3.20.0/commons-lang3-3.20.0.jar",
)


def download(url, target, sha256=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        with target.open("rb") as stream:
            if sha256 is None or hashlib.file_digest(stream, "sha256").hexdigest() == sha256:
                return target
    request = Request(url, headers={"User-Agent": "fn2mc/1.0"})
    with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        path = Path(temporary.name)
        try:
            with urlopen(request, timeout=90) as response:
                shutil.copyfileobj(response, temporary)
            temporary.close()
            with path.open("rb") as stream:
                if sha256 and hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                    raise ValueError(f"Unexpected checksum for {target.name}")
            path.replace(target)
        finally:
            temporary.close()
            path.unlink(missing_ok=True)
    return target


def model_path(quality):
    name = f"pose_landmarker_{quality.lower()}"
    url = f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/{name}/float16/latest/{name}.task"
    return download(url, CACHE / "models" / f"{name}.task", MODELS[quality])


def jdk():
    executable = "java.exe" if os.name == "nt" else "java"
    java = shutil.which(executable)
    if java and Path(java).with_name(executable.replace("java", "javac")).exists():
        version = subprocess.run([java, "-version"], capture_output=True, text=True, check=True)
        major = int(version.stderr.split('"')[1].split(".")[0])
        if major >= 25:
            return Path(java)
    installed = list(JAVA_DIR.glob(f"jdk-*/bin/{executable}"))
    if installed:
        return installed[0]
    if os.name != "nt":
        raise RuntimeError("Java 25 JDK is required for the 26.3 export bridge.")
    archive = download("https://api.adoptium.net/v3/binary/latest/25/ga/windows/x64/jdk/hotspot/normal/eclipse",
                       JAVA_DIR / "temurin25.zip")
    with ZipFile(archive) as bundle:
        bundle.extractall(JAVA_DIR)
    return next(JAVA_DIR.glob(f"jdk-*/bin/{executable}"))


def install_bridge():
    jobs = [(url, JAVA_DIR / "lib" / name, digest) for name, (url, digest) in MODS.items()]
    jobs += [("https://libraries.minecraft.net/" + lib, JAVA_DIR / "lib" / lib.rsplit("/", 1)[1], None)
             for lib in LIBRARIES]
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(lambda job: download(*job), jobs))
    for jar in ("pal.jar", "emotecraft.jar"):
        with ZipFile(JAVA_DIR / "lib" / jar) as mod:
            for member in mod.namelist():
                if member.startswith("META-INF/jars/") and member.endswith(".jar"):
                    name = member.rsplit("/", 1)[1]
                    if name.split("-", 1)[0] in {"lexer", "parser", "runtime", "services", "concentus", "common"}:
                        (JAVA_DIR / "lib" / name).write_bytes(mod.read(member))
    java = jdk()
    classes = JAVA_DIR / "classes"
    classes.mkdir(exist_ok=True)
    compiler = java.with_name(java.name.replace("java", "javac"))
    subprocess.run([str(compiler), "-encoding", "UTF-8", "-cp", str(JAVA_DIR / "lib" / "*"),
                    "-d", str(classes), str(SOURCE)], check=True)
    (JAVA_DIR / "executable.txt").write_text(str(java), encoding="utf-8")


if __name__ == "__main__":
    install_bridge()
    model_path("Heavy")
