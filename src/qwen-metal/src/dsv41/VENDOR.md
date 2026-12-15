# DS4 driver provenance

This directory vendors the DeepSeek-V4.1 driver from
[Niko1221/Strata](https://github.com/Niko1221/Strata) at
`c62d5e3a15b40ea51c96aae9e8d36928965f53ab`. The donor's root
`CMakeLists.txt` identifies the driver as Project Maya's `maya-ds4`, MIT.
The donor's Project Maya copyright notice and MIT license are reproduced in
[NOTICE.md](NOTICE.md) and [LICENSE](LICENSE).

The import uses the driver's `src/dsv41` tree and its `vendor/` sources.
The shared transitive `strata/dsv41` headers are resolved from Maya's
existing `src/qwen-metal/include` tree, which matches this revision.
The Metal target uses the existing EXL3 legacy stub in
`src/qwen-metal/metal/src/engine`. The CUDA legacy source and standalone
CUDA sampler test are outside this target's source manifest.
