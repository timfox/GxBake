/*
gc_flare.c - procedural lens flares (.gcflare). See gc_flare.h.
*/
#include <math.h>
#include <string.h>
#include "gc_flare.h"

#ifdef GC_FLARE_GX
#include <ogc/gx.h>
#endif

#define HEADER 20
#define ELEMENT 24

static uint32_t rd32( const uint8_t *p ) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static uint16_t rd16( const uint8_t *p ) { return (uint16_t)((p[0] << 8) | p[1]); }
static float rdf( const uint8_t *p )
{
	uint32_t u = rd32( p );
	float f;
	memcpy( &f, &u, 4 );
	return f;
}

int gc_flare_parse( const uint8_t *blob, size_t len, gc_flare_t *flare )
{
	int i, n;

	if( !blob || len < HEADER || memcmp( blob, "GCFL", 4 ) || rd16( blob + 4 ) != 1 )
		return -1;
	n = rd16( blob + 6 );
	if( len < (size_t)HEADER + (size_t)n * ELEMENT )
		return -1;
	flare->elements = blob + HEADER;
	flare->count = n;
	flare->shapes = rd16( blob + 8 );
	flare->fade_edge = rdf( blob + 12 );
	flare->base_size = rdf( blob + 16 );
	for( i = 0; i < n; i++ )
		if( flare->elements[i * ELEMENT] >= flare->shapes )
			return -1;
	return 0;
}

float gc_flare_fade( const gc_flare_t *flare, float lx, float ly, float sw, float sh )
{
	float ex = (float)fabs( lx - sw * 0.5f ) / (sw * 0.5f);
	float ey = (float)fabs( ly - sh * 0.5f ) / (sh * 0.5f);
	float e = ex > ey ? ex : ey;

	if( e >= 1.0f )
		return 0.0f;
	if( flare->fade_edge <= 0.0f )
		return 1.0f;
	e = (1.0f - e) / flare->fade_edge;
	return e < 1.0f ? e : 1.0f;
}

int gc_flare_layout( const gc_flare_t *flare, float lx, float ly, float sw, float sh, float visibility,
	gc_flare_quad_t *out, int max )
{
	float cx = sw * 0.5f, cy = sh * 0.5f, fade, axis;
	int i, n = 0;

	if( visibility < 0.0f ) visibility = 0.0f;
	if( visibility > 1.0f ) visibility = 1.0f;
	fade = gc_flare_fade( flare, lx, ly, sw, sh ) * visibility;
	if( fade <= 0.0f )
		return 0;
	axis = (float)atan2( cy - ly, cx - lx );
	for( i = 0; i < flare->count && n < max; i++ )
	{
		const uint8_t *e = flare->elements + i * ELEMENT;
		float pos = rdf( e + 8 ), scale = rdf( e + 12 ), rot = rdf( e + 16 ), aspect = rdf( e + 20 );
		float a = e[5] / 255.0f * fade;
		gc_flare_quad_t *q = &out[n];

		if( a <= 0.0f )
			continue;
		q->shape = e[0];
		q->x = lx + (cx - lx) * pos;
		q->y = ly + (cy - ly) * pos;
		q->hh = scale * flare->base_size * sh * 0.5f;
		q->hw = q->hh * aspect;
		q->angle = rot * 0.017453292519943295f + ((e[1] & GC_FLARE_ROTATE) ? axis : 0.0f);
		q->rgba[0] = e[2] / 255.0f;
		q->rgba[1] = e[3] / 255.0f;
		q->rgba[2] = e[4] / 255.0f;
		q->rgba[3] = a;
		n++;
	}
	return n;
}

void gc_flare_corners( const gc_flare_quad_t *q, float xy[8] )
{
	static const float sx[4] = { -1, 1, 1, -1 }, sy[4] = { -1, -1, 1, 1 };
	float c = (float)cos( q->angle ), s = (float)sin( q->angle );
	int k;

	for( k = 0; k < 4; k++ )
	{
		float px = sx[k] * q->hw, py = sy[k] * q->hh;
		xy[k * 2 + 0] = q->x + px * c - py * s;
		xy[k * 2 + 1] = q->y + px * s + py * c;
	}
}

#ifdef GC_FLARE_GX
static uint8_t to8( float v )
{
	v = v * 255.0f + 0.5f;
	return (uint8_t)(v < 0.0f ? 0 : v > 255.0f ? 255 : v);
}

void gc_flare_draw( const gc_flare_quad_t *quads, int n, float z, void (*bind)( int shape, void *user ), void *user )
{
	static const float st[8] = { 0, 0, 1, 0, 1, 1, 0, 1 };
	int i, k, bound = -1;

	GX_SetBlendMode( GX_BM_BLEND, GX_BL_ONE, GX_BL_ONE, GX_LO_CLEAR );
	for( i = 0; i < n; i++ )
	{
		const gc_flare_quad_t *q = &quads[i];
		float xy[8];
		/* additive: fold alpha into the colour so the blend needs no source alpha */
		uint8_t r = to8( q->rgba[0] * q->rgba[3] ), g = to8( q->rgba[1] * q->rgba[3] ), b = to8( q->rgba[2] * q->rgba[3] );

		if( q->shape != bound && bind )
		{
			bind( q->shape, user );
			bound = q->shape;
		}
		gc_flare_corners( q, xy );
		GX_Begin( GX_QUADS, GX_VTXFMT0, 4 );
		for( k = 0; k < 4; k++ )
		{
			GX_Position3f32( xy[k * 2], xy[k * 2 + 1], z );
			GX_Color4u8( r, g, b, 255 );
			GX_TexCoord2f32( st[k * 2], st[k * 2 + 1] );
		}
		GX_End();
	}
}
#endif
