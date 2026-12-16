/*
gc_imposter.h - imposters (.gcimp) for the Xash3D GameCube port (or any libogc program).

`gxbake imposter` (and `[[imposter]]` rules in a gxbake.toml) render a model from many
directions into one atlas (NAME.tpl: colour, and with --normals a second image of
view-space normals) and write NAME.gcimp, which this file reads. To draw one:

  1. gc_imp_pick with the direction from the object to the camera, in the object's
     own space (rotate the world-space vector by the inverse of the object's yaw):
     the nearest frame a, the next frame b and b's blend weight t;
  2. gc_imp_uv for the frame's rectangle in the atlas;
  3. gc_imp_corners for the quad: upright (turns about Z only) for the ring layout,
     facing the camera for the octa layout, centred where the bake centred the model;
  4. draw it with alpha test (GX_SetAlphaCompare GX_GEQUAL 128) or, to cross-fade, draw
     a and b with alphas 1-t and t. Behind GC_IMP_GX, gc_imp_draw emits the quad.

Layouts: ring = yaws views around Z at each stored pitch (frame = pitch_row * yaws +
yaw_index; yaw index k is seen from 360*k/yaws degrees, the camera at +X looking at the
model's front); octa = a grid x grid hemi-octahedral map of the upper hemisphere.
Plain C89, byte-wise big-endian reads, no allocation; GxBake's tests compile it on the host
and check that it picks the same frames as GxBake's own pick().
*/
#ifndef GC_IMPOSTER_H
#define GC_IMPOSTER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GC_IMP_RING 0
#define GC_IMP_OCTA 1
#define GC_IMP_MAX_PITCH 16

typedef struct
{
	int layout;		/* GC_IMP_RING or GC_IMP_OCTA */
	int normals;		/* the TPL holds a second image: view-space normals */
	int cols, rows;		/* frames across and down the atlas */
	int frame_w, frame_h;	/* atlas cell in texels, gutter included */
	int atlas_w, atlas_h;
	int yaws;		/* ring */
	int grid;		/* octa */
	int pitches;		/* ring: rows of pitch */
	float pitch[GC_IMP_MAX_PITCH];	/* degrees */
	float world_w, world_h;	/* quad size in world units */
	float centre[3];	/* object-space point at the quad's centre */
	int gutter;		/* texels around each picture */
} gc_imp_t;

typedef struct
{
	int a, b;		/* frames */
	float t;		/* weight of b */
} gc_imp_pick_t;

/* 0 on success, -1 if this is not a .gcimp or it is truncated. */
int gc_imp_parse( const uint8_t *blob, size_t len, gc_imp_t *imp );
int gc_imp_frames( const gc_imp_t *imp );
/* to_cam: object -> camera direction in object space (need not be unit length). */
void gc_imp_pick( const gc_imp_t *imp, const float to_cam[3], gc_imp_pick_t *pick );
/* u0, v0, u1, v1 of a frame's picture (inside its gutter). */
void gc_imp_uv( const gc_imp_t *imp, int frame, float uv[4] );
/* World corners (top-left, top-right, bottom-right, bottom-left) of the quad for an object at
 * origin with yaw (degrees about Z), seen from cam (world). */
void gc_imp_corners( const gc_imp_t *imp, const float origin[3], float yaw, const float cam[3], float out[4][3] );

#ifdef GC_IMP_GX
/* One GX_QUADS (vertex format 0: position xyz f32, colour rgba8, texcoord 0 st f32) for frame
 * with this alpha (0..255); the caller binds the atlas and sets the alpha test or blend. */
void gc_imp_draw( const gc_imp_t *imp, const float corners[4][3], int frame, uint8_t alpha );
#endif

#ifdef __cplusplus
}
#endif

#endif /* GC_IMPOSTER_H */
