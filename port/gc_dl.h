/*
gc_dl.h - GXDL display-list packs from `gxbake dl` / `gxbake squeeze --emit`.

Drop-in C89 (plus <stdint.h>), like gc_pack.h. gc_dl_parse checks a blob and
fills a gc_dl_t; gc_dl_walk runs one batch's display list on the CPU (counts
triangles and checks every index is inside its array), which is what the
host tests use and what a debug build can call once at load. The GX calls
(gc_dl_setup, gc_dl_draw) sit behind GC_DL_GX.

Each attribute of a GXDL pack has its own mode and vertex format, chosen by
GxBake per model: const (not in the list; a material colour, or a fixed
texcoord), direct, or an 8/16-bit index into an array in the blob. In a
version 2 pack, big meshes are cut into batches ("windows") that each have
their own small arrays, so their indices fit 8 bits. Positions
were recentred: add gc_dl_t.offset to the model matrix's translation.

Load the blob 32-byte aligned and DCFlushRange it: GX fetches the arrays and
the display lists straight from it. Format: GxBake gxbake/core/gxdl.py.
*/
#ifndef GC_DL_H
#define GC_DL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GC_DL_MAX_ATTRS 4
#define GC_DL_MAX_BATCHES 256

enum { GC_DL_CONST = 0, GC_DL_DIRECT = 1, GC_DL_INDEX8 = 2, GC_DL_INDEX16 = 3 };
enum { GC_DL_POS = 9, GC_DL_NRM = 10, GC_DL_CLR0 = 11, GC_DL_TEX0 = 13 };
#define GC_DL_FLAG_OCT 0x8000u	/* normal index into the engine's 256-entry octahedral table */
#define GC_DL_MODULATE 1u
#define GC_DL_FLAG_WINDOW 0x4000u	/* version 2: index8 into each batch's own array (gc_dl_window) */

typedef struct
{
	uint8_t attr, mode, comp, frac, cnt, stride;
	uint16_t flags;
	uint32_t array_ofs, entries;
} gc_dl_attr_t;

typedef struct
{
	uint16_t material;
	uint32_t dl_ofs, dl_bytes, triangles;
} gc_dl_batch_t;

typedef struct
{
	const uint8_t *blob;
	size_t size;
	uint8_t vtxfmt, nattr;
	uint16_t nbatch;
	uint16_t version;
	uint16_t flags;	/* GC_DL_MODULATE: CLR0 holds AO or light; use GX_MODULATE, not GX_REPLACE */
	float offset[3];
	const uint8_t *windows;	/* version 2: nbatch × nattr × { u32 offset, u32 entries }, else NULL */
	gc_dl_attr_t attr[GC_DL_MAX_ATTRS];
	gc_dl_batch_t batch[GC_DL_MAX_BATCHES];
} gc_dl_t;

/* 1 on success, 0 if blob is not a well-formed GXDL pack. */
int gc_dl_parse( const uint8_t *blob, size_t size, gc_dl_t *out );
/* The array batch i reads attribute slot j from: its offset in the blob and entry count. */
void gc_dl_array( const gc_dl_t *dl, unsigned i, unsigned j, uint32_t *ofs, uint32_t *entries );
/* Bytes one vertex takes in the display list. */
unsigned gc_dl_vertex_bytes( const gc_dl_t *dl );
/* Runs batch i: triangles drawn, or -1 if the list is malformed or an index is out of range. */
long gc_dl_walk( const gc_dl_t *dl, unsigned i );

#ifdef GC_DL_GX
/* Vertex descriptors, formats and arrays for every attribute (vertex format dl->vtxfmt).
 * oct_table: the engine's 256 × s8[3] octahedral normals (frac 6), or NULL if none is used. */
void gc_dl_setup( const gc_dl_t *dl, const void *oct_table );
/* Draws batch i; for a windowed pack it first points the windowed attributes' arrays at the batch's own. */
void gc_dl_draw( const gc_dl_t *dl, unsigned i );
#endif

#ifdef __cplusplus
}
#endif

#endif
