"""Compiles the solver when the package is installed, and says for which system the wheel is. Without the second, pip would install
the library for one system on all others too."""
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

# What there are libraries for. The number is the oldest macOS that loads them.
TAGS = {("darwin", "arm64"): "macosx_15_0_arm64", ("linux", "x86_64"): "linux_x86_64", ("linux", "aarch64"): "linux_aarch64"}


class SystemOfTheLibrary(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        system = sys.platform, platform.machine()
        if system not in TAGS:
            raise RuntimeError(f"diffeqrust cannot be built for {' '.join(system)}, only for {', '.join(' '.join(s) for s in TAGS)}")
        if shutil.which("cargo") is None:
            raise RuntimeError("diffeqrust is compiled when it is installed, and that needs Rust: install it from https://rustup.rs, then try again")
        subprocess.run([Path(self.root).parent / "build.sh"], check=True)
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{TAGS[system]}"
