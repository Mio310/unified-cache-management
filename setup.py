"""Build and install the native UCM libraries through the root CMake project."""
import os
from pathlib import Path
import shlex
import subprocess
import sys

from setuptools import Extension, find_namespace_packages, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent


class CMakeBuild(build_ext):
    def run(self):
        build = Path(self.build_temp).resolve()
        destination = ROOT if self.inplace else Path(self.build_lib).resolve()
        args = ["cmake", "-S", str(ROOT), "-B", str(build), "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
                f"-DCMAKE_INSTALL_PREFIX={destination}",
                f"-DPython_EXECUTABLE={sys.executable}"]
        args.extend(shlex.split(os.environ.get("CMAKE_ARGS", "")))
        subprocess.run(args, check=True)
        subprocess.run(["cmake", "--build", str(build), "--parallel",
                        os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4")], check=True)
        subprocess.run(["cmake", "--install", str(build), "--component", "ucm"], check=True)


setup(
    version=dict(line.split("=", 1) for line in (ROOT / "version.ini").read_text().splitlines()
                 if line and not line.startswith("#"))["UCM_VERSION"],
    packages=find_namespace_packages(include=["ucm", "ucm.*"]),
    ext_modules=[Extension("ucm._native", sources=[])],
    cmdclass={"build_ext": CMakeBuild},
    include_package_data=False,
    zip_safe=False,
)
