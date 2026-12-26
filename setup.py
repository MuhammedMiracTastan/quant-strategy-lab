from __future__ import annotations

import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

if sys.platform == "win32":
    extra_compile_args = [
        "/O2",
        "/Ob2",
        "/Oi",
        "/Ot",
        "/fp:precise",
        "/W4",
        "/external:anglebrackets",
        "/external:W0",
        "/EHsc",
    ]
else:
    extra_compile_args = ["-O3", "-fno-fast-math", "-Wall", "-Wextra", "-Wpedantic"]

ext_modules = [
    Pybind11Extension(
        "engine._cpp_simulator",
        ["cpp/simulator_bindings.cpp"],
        depends=["cpp/simulator_core.hpp", "cpp/batch_engine.hpp"],
        cxx_std=20,
        extra_compile_args=extra_compile_args,
    ),
]

setup(
    name="quant-strategy-lab-cpp",
    version="0.2.0",
    description="C++20 pybind11 M1 backtest simulation kernel for quant-strategy-lab",
    packages=["engine"],
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
