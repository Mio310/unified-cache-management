Bundled source dependencies: fmt 11.2.0, spdlog v1.15.3, pybind11 v3.0.1, zlib v1.3.1.

Each archive includes its upstream license. Archives contain source, not prebuilt libraries; CMake verifies the SHA256 values recorded in manifest.json. The default UCM/SPLI native build uses these local archives. Python packages, the compiler and the selected platform SDK (CUDA or CANN) must be installed separately.

Optional upstream modules and the full upstream unit test suite may require additional dependencies. Set `UCM_USE_BUNDLED_DEPS=OFF` to use the original UCM dependency configuration.
