# Byte order

The GameCube is big-endian. Its Gekko CPU is a PowerPC running big-endian, and the GX
hardware reads texels (RGB565, RGB5A3, CMPR colour endpoints), TLUTs, display lists and
vertex arrays as big-endian words. GxBake therefore writes every GameCube-native file
big-endian, and checks that it did.

## What is big-endian

| Output | Written by |
| --- | --- |
| `.gct` world/texture packs (GCWT) | `gct.write_gct` |
| `.gsk` skin packs, `.gsv` vertex packs | `squeeze.write_skin_pack`, `vertpack.write_vertex_pack` |
| `.tpl`, `.bti`, `.gxm` | `tpl.write_tpl`, `tpl.write_bti`, `pbr` |
| `.cmp` sky sides (raw CMPR) | `cmpr`, `skybox` |
| `.thp` movies, `.dsp` ADPCM | `thp.write_thp`, `dspadpcm` |
| `.gcam` camera tracks, `.gclm` lightmap tables | `camera.write_gcam`, `radiosity.gclm_bytes` |
| Yaz0 (`.yaz0`, `.szs`, or any file squeezed in place) | `yaz0.compress` |
| `.gcvid` v3 (`GCV3`: header, offsets, tile indices, RGB565 texels in GX tile order) | `media.encode_gcvid` |
| `.gcpcm` (`GCPB` header and s16 samples) | `media.gcpcm_bytes` |

## What is little-endian, on purpose

* **PC formats, by their specification**: GoldSrc `.mdl`, `.bsp`, `.spr`, `.wad`, Quake
  `.lmp`, RIFF `.wav`. Xash3D loads these through its `LittleLong`/`LittleShort` path on
  every platform, so the port expects them exactly as the PC tools write them.
* **Legacy `.gcvid`/`.gcpcm` (`GCV2`/`GCPA`)**, only when asked for with `--legacy-gcvid`.
  These are for port builds whose intro player (`engine/client/avi/avi_gc.c`) predates
  `GCV3`/`GCPB`. The patched player reads both.

The list with reasons is `byteorder.LE_SPEC_WRITERS` in
[`gxbake/core/byteorder.py`](../gxbake/core/byteorder.py).

## How it is enforced

* **Source scan** (`tests/test_byteorder.py`, runs in CI). It fails on:
  * any `struct` format without an explicit byte order (`@`, `=` or no prefix), since
    those use the host's order;
  * `.tobytes()` of a multi-byte numpy dtype in host order;
  * any little-endian write (`<` in `struct.pack`/`pack_into`/`Struct`, a `<` numpy
    dtype, `to_bytes(..., "little")`) in a module that is not in `LE_SPEC_WRITERS`.

  Reading little-endian sources (`struct.unpack('<…')`) is always fine.
* **Header checks** (`byteorder.check_bytes` / `check_tree`). Each GameCube-native
  format's header is read big-endian and sanity-checked (magic, version, counts against
  the file size, sample/nibble counts). A header that only makes sense read
  little-endian is reported as byte-swapped.
  * `gxbake convert` (and Convert in the app) refuses to write a byte-swapped file and
    fails that asset.
  * `gxbake build` stops when a unit writes one.
  * `gxbake validate` lists them with the disc builder's other checks.
  * `gxbake endian <files or folders>` checks just this. `--all` lists every file,
    `--json` prints the findings as JSON, and the exit code is 1 when anything is swapped.
* **Helpers for new writers**: `byteorder.pack`, `pack_into` and `Be` (a `struct.Struct`)
  refuse any format that does not start with `>`. `byteorder.be_array(a, "u2")` returns
  a numpy array as big-endian bytes on any host.
