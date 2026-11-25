#!/usr/bin/env python3
"""Build a pinned, offline Mesa AGX compiler in the project directory."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "asahi/toolchain"
PIN = "ddaf85e353442d9d7f192fdcf1823e652e3f2ee3"
SHA256 = "d77351a6e4097d2592eab62f45a47a46528c0859b9c021c87a44a9a21b1cbb39"
for tool in ("meson", "ninja", "clang", "llvm-spirv", "spirv-link", "pkg-config"):
    if not shutil.which(tool):
        raise SystemExit(f"Missing build dependency: {tool}")
if not Path("/usr/share/clc/spirv64-mesa3d-.spv").is_file():
    raise SystemExit("Install libclc for the system LLVM version")
WORK.mkdir(exist_ok=True)
archive = WORK / "mesa.tar.gz"
if not archive.exists():
    urllib.request.urlretrieve(f"https://codeload.github.com/chaotic-cx/mesa-mirror/tar.gz/{PIN}", archive)
if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
    raise SystemExit("Mesa archive SHA256 mismatch")
if not (WORK / "meson.build").exists():
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            parts = Path(member.name).parts[1:]
            if not parts:
                continue
            member.name = str(Path(*parts))
            tf.extract(member, WORK, filter="data")
# Restore the pinned compiler source on upgrades from the secondary-only
# integration. Runtime USC packets now handle preambles and promoted constants.
with tarfile.open(archive) as tf:
    member = next(m for m in tf.getmembers()
                  if m.name.endswith("/src/asahi/clc/asahi_clc.c"))
    (WORK / "src/asahi/clc/asahi_clc.c").write_bytes(tf.extractfile(member).read())
subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(WORK/"python"),
                "mako", "pyyaml", "packaging"], check=True)
env = {**os.environ, "PYTHONPATH": str(WORK/"python")}
if not (WORK / "build/build.ninja").exists():
    subprocess.run(["meson", "setup", str(WORK/"build"), str(WORK),
        "-Dgallium-drivers=[]", "-Dvulkan-drivers=[]", "-Dtools=asahi",
        "-Dplatforms=[]", "-Dglx=disabled", "-Degl=disabled", "-Dgbm=disabled",
        "-Dgles1=disabled", "-Dgles2=disabled", "-Dopengl=false", "-Dllvm=enabled",
        "-Dbuild-tests=false", "-Dmesa-clc=enabled", "-Dprecomp-compiler=enabled",
        "-Dvideo-codecs=[]"], check=True, env=env)
subprocess.run(["ninja", "-C", str(WORK/"build"), "-j6",
                "src/asahi/clc/asahi_clc", "src/compiler/clc/mesa_clc"], check=True, env=env)
