/*
gc_flare.h - procedural lens flares (.gcflare) for the Xash3D GameCube port (or any libogc program).

`gxbake flare` (and `[[flare]]` rules in a gxbake.toml) write NAME.tpl (white element
shapes, I4/I8 except a coloured spectral ring) and NAME.gcflare (the layout). Each frame:

  1. project the light to screen pixels (y down) and measure how visible it is (0..1):
     a GX_PeekZ / occlusion query / trace against the world, smoothed over a few frames;
  2. gc_flare_layout gives one quad per element: centre, half size, angle, colour;
  3. draw them additively (GX_BL_ONE, GX_BL_ONE) with the element colour in TEV
     (vertex colour or konst) times the shape texture; behind GC_FLARE_GX,
     gc_flare_draw does this for you with an orthographic projection already loaded.

Placement: pos 0 is the light, 1 the screen centre, 2 the light mirrored through it.
half_h = scale * base_size * screen_h / 2, half_w = half_h * aspect. Elements with the
rotate flag turn with the light->centre axis. alpha = element alpha * visibility *
edge fade, the fade falling to 0 over the last fade_edge of the way to the border.

Plain C89, byte-wise big-endian reads, bounds checked in gc_flare_parse, no allocation.
GxBake's tests compile it on the host (-Werror) and check it places quads exactly where
GxBake's own layout() does.
*/
#ifndef GC_FLARE_H
#define GC_FLARE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GC_FLARE_ROTATE 1

typedef struct
{
	const uint8_t *elements;	/* 24 bytes each, big-endian */
	int count;
	int shapes;		/* images in the companion TPL */
	float fade_edge;
	float base_size;
} gc_flare_t;

typedef struct
{
	int shape;		/* TPL image index */
	float x, y;		/* centre, screen pixels (y down) */
	float hw, hh;		/* half width / height in pixels */
	float angle;		/* radians from +x toward +y (y is down, so clockwise on screen) */
	float rgba[4];		/* 0..1; alpha already holds visibility and edge fade */
} gc_flare_quad_t;

/* 0 on success, -1 if this is not a .gcflare, it is truncated, or a shape index is out of range. */
int gc_flare_parse( const uint8_t *blob, size_t len, gc_flare_t *flare );
/* Edge fade (0..1) for a light at (lx, ly) on an sw x sh screen. */
float gc_flare_fade( const gc_flare_t *flare, float lx, float ly, float sw, float sh );
/* Fill up to max quads; returns how many. Elements with nothing to show are left out. */
int gc_flare_layout( const gc_flare_t *flare, float lx, float ly, float sw, float sh, float visibility,
	gc_flare_quad_t *out, int max );
/* The four corners of a quad (x, y pairs: top-left, top-right, bottom-right, bottom-left before rotation). */
void gc_flare_corners( const gc_flare_quad_t *q, float xy[8] );

#ifdef GC_FLARE_GX
/* Draw quads as GX_QUADS (vertex format 0: position xyz f32, colour rgba8, texcoord 0 st f32)
 * at depth z with additive blending. bind(shape, user) loads that shape's texture into
 * GX_TEXMAP0 (gc_tpl_bind from gc_mat.c does it); it is called only when the shape changes. */
void gc_flare_draw( const gc_flare_quad_t *quads, int n, float z, void (*bind)( int shape, void *user ), void *user );
#endif

#ifdef __cplusplus
}
#endif

#endif /* GC_FLARE_H */
