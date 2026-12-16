# Third-party notices

GxBake's own code is MIT licensed (see [LICENSE](LICENSE)). Parts of it are ported from the projects below, under their licenses.

## ValveResourceFormat

The Source 2 readers (`gxbake/core/vres.py`, `kv3.py`, `kv3text.py`, `valvecomp.py`, `vtex.py`, `vsnd.py`, `vmdl.py`, `vanim.py`) follow the file layouts, decoders and lookup rules of [ValveResourceFormat](https://github.com/ValveResourceFormat/ValveResourceFormat).

```
The MIT License (MIT)

Copyright (c) 2015 ValveResourceFormat Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## meshoptimizer

The vertex and index buffer decoders in `gxbake/core/valvecomp.py` port [meshoptimizer](https://github.com/zeux/meshoptimizer)'s codecs (by way of ValveResourceFormat).

```
MIT License

Copyright (c) 2016-2025 Arseny Kapoulkine

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## vbf-fs

The VBF archive reader and writer (`gxbake/core/vbf.py`, `gxbake vbf`) port the archive layout, block rules and commands of [vbf-fs](https://github.com/michivi/vbf-fs) by Le Tuan (michivi).

```
Copyright 2020 Michivi

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Optional image decoders

These are not part of GxBake's code. They are imported only when installed (`gxbake[images]`, `gxbake[jxl]`) and the executable bundles the ones in `gxbake[images]`:

| Package | Used for | Licence |
| --- | --- | --- |
| [pillow-heif](https://github.com/bigcat88/pillow_heif) | HEIC / HEIF | BSD-3-Clause (bundles libheif, LGPL-3.0, as a shared library) |
| [OpenEXR](https://github.com/AcademySoftwareFoundation/openexr) | `.exr` | BSD-3-Clause |
| [resvg-py](https://github.com/baseplate-admin/resvg-py) | SVG | MIT (resvg itself: Apache-2.0 / MIT) |
| [psd-tools](https://github.com/psd-tools/psd-tools) | Photoshop layers | MIT |
| [rawpy](https://github.com/letmaik/rawpy) | camera RAW | MIT (bundles LibRaw, LGPL-2.1 / CDDL-1.0) |
| [texture2ddecoder](https://github.com/K0lb3/texture2ddecoder) | ASTC, PVRTC, ATC, ETC | MIT |
| [pillow-jxl-plugin](https://github.com/Isotr0py/pillow-jxl-plugin) | JPEG XL | GPL-3.0-or-later; not bundled, install separately |

## NormalMap-Online

`gxbake/core/normalmap.py` reimplements, in numpy, the maps of [NormalMap-Online](https://github.com/cpetry/NormalMap-Online) by Christian Petry: its normal-map (Sobel/Scharr), normal-from-four-pictures, displacement, ambient-occlusion and specular shaders, their settings and its two-pass blur/sharpen, so that `exact=True` reproduces the web app's output. `tests/nmo_parity/` holds reference renders of its shaders; none of its code is included.

```
MIT License

Copyright (c) 2019 Christian Petry

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
