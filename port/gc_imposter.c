/*
gc_imposter.c - imposters (.gcimp). See gc_imposter.h.
*/
#include <math.h>
#include <string.h>
#include "gc_imposter.h"

#ifdef GC_IMP_GX
#include <ogc/gx.h>
#endif

#define HEADER 44
#define PI_F 3.14159265358979f

static uint32_t rd32( const uint8_t *p ) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static uint16_t rd16( const uint8_t *p ) { return (uint16_t)((p[0] << 8) | p[1]); }
static float rdf( const uint8_t *p )
{
	uint32_t u = rd32( p );
	float f;
	memcpy( &f, &u, 4 );
	return f;
}

int gc_imp_parse( const uint8_t *blob, size_t len, gc_imp_t *imp )
{
	int i, n2, np;

	if( !blob || len < HEADER || memcmp( blob, "GCIM", 4 ) || rd16( blob + 4 ) != 1 || blob[6] > GC_IMP_OCTA )
		return -1;
	memset( imp, 0, sizeof( *imp ));
	imp->layout = blob[6];
	imp->normals = blob[7] & 1;
	imp->cols = rd16( blob + 8 );
	imp->rows = rd16( blob + 10 );
	imp->frame_w = rd16( blob + 12 );
	imp->frame_h = rd16( blob + 14 );
	imp->atlas_w = rd16( blob + 16 );
	imp->atlas_h = rd16( blob + 18 );
	n2 = rd16( blob + 20 );
	np = rd16( blob + 22 );
	imp->world_w = rdf( blob + 24 );
	imp->world_h = rdf( blob + 28 );
	for( i = 0; i < 3; i++ )
		imp->centre[i] = rdf( blob + 32 + i * 4 );
	if( np > GC_IMP_MAX_PITCH || len < (size_t)HEADER + (size_t)np * 4 + 4 || !imp->cols || !imp->atlas_w || !imp->atlas_h || !n2 )
		return -1;
	if( imp->layout == GC_IMP_RING )
	{
		imp->yaws = n2;
		imp->pitches = np ? np : 1;
		for( i = 0; i < np; i++ )
			imp->pitch[i] = rdf( blob + HEADER + i * 4 );
	}
	else
		imp->grid = n2;
	imp->gutter = rd16( blob + HEADER + np * 4 );
	if( gc_imp_frames( imp ) > imp->cols * imp->rows )
		return -1;
	return 0;
}

int gc_imp_frames( const gc_imp_t *imp )
{
	return imp->layout == GC_IMP_RING ? imp->yaws * imp->pitches : imp->grid * imp->grid;
}

void gc_imp_pick( const gc_imp_t *imp, const float d[3], gc_imp_pick_t *pick )
{
	if( imp->layout == GC_IMP_RING )
	{
		float yaw = (float)atan2( d[1], d[0] ), pitch, f, best = 1e30f;
		int row = 0, k0, k1, i;

		if( yaw < 0.0f )
			yaw += 2.0f * PI_F;
		pitch = (float)atan2( d[2], sqrt( d[0] * d[0] + d[1] * d[1] )) * (180.0f / PI_F);
		for( i = 0; i < imp->pitches; i++ )
		{
			float e = (float)fabs( imp->pitch[i] - pitch );
			if( e < best ) { best = e; row = i; }
		}
		f = yaw / (2.0f * PI_F) * (float)imp->yaws;
		k0 = (int)floor( f );
		pick->t = f - (float)k0;
		k0 %= imp->yaws;
		k1 = (k0 + 1) % imp->yaws;
		if( pick->t >= 0.5f )
		{
			pick->a = row * imp->yaws + k1;
			pick->b = row * imp->yaws + k0;
			pick->t = 1.0f - pick->t;
		}
		else
		{
			pick->a = row * imp->yaws + k0;
			pick->b = row * imp->yaws + k1;
		}
	}
	else
	{
		float x = d[0], y = d[1], z = d[2] > 0.0f ? d[2] : 0.0f, s, u, v, fx, fy;
		int g = imp->grid, i, j;

		s = (float)(fabs( x ) + fabs( y )) + z;
		if( s > 0.0f ) { x /= s; y /= s; } else { x = y = 0.0f; }
		u = x + y;
		v = x - y;
		fx = (u + 1.0f) * 0.5f * (float)g - 0.5f;
		fy = (v + 1.0f) * 0.5f * (float)g - 0.5f;
		if( fx < 0.0f ) fx = 0.0f;
		if( fx > (float)(g - 1)) fx = (float)(g - 1);
		if( fy < 0.0f ) fy = 0.0f;
		if( fy > (float)(g - 1)) fy = (float)(g - 1);
		i = (int)floor( fx + 0.5f );
		j = (int)floor( fy + 0.5f );
		pick->a = pick->b = j * g + i;
		pick->t = 0.0f;
	}
}

void gc_imp_uv( const gc_imp_t *imp, int frame, float uv[4] )
{
	int c = frame % imp->cols, r = frame / imp->cols;
	float x = (float)(c * imp->frame_w + imp->gutter), y = (float)(r * imp->frame_h + imp->gutter);

	uv[0] = x / (float)imp->atlas_w;
	uv[1] = y / (float)imp->atlas_h;
	uv[2] = (x + (float)(imp->frame_w - 2 * imp->gutter)) / (float)imp->atlas_w;
	uv[3] = (y + (float)(imp->frame_h - 2 * imp->gutter)) / (float)imp->atlas_h;
}

static void norm3( float v[3] )
{
	float l = (float)sqrt( v[0] * v[0] + v[1] * v[1] + v[2] * v[2] );
	if( l > 1e-12f ) { v[0] /= l; v[1] /= l; v[2] /= l; }
}

void gc_imp_corners( const gc_imp_t *imp, const float origin[3], float yaw, const float cam[3], float out[4][3] )
{
	float cy = (float)cos( yaw * (PI_F / 180.0f) ), sy = (float)sin( yaw * (PI_F / 180.0f) );
	float c[3], f[3], right[3], up[3];
	float hw = imp->world_w * 0.5f, hh = imp->world_h * 0.5f;
	int k;
	static const float sx[4] = { -1, 1, 1, -1 }, sz[4] = { 1, 1, -1, -1 };

	c[0] = origin[0] + imp->centre[0] * cy - imp->centre[1] * sy;
	c[1] = origin[1] + imp->centre[0] * sy + imp->centre[1] * cy;
	c[2] = origin[2] + imp->centre[2];
	f[0] = c[0] - cam[0];	/* camera -> quad */
	f[1] = c[1] - cam[1];
	f[2] = imp->layout == GC_IMP_RING ? 0.0f : c[2] - cam[2];
	norm3( f );
	if( imp->layout == GC_IMP_RING || (float)fabs( f[2] ) < 0.999f )
	{
		/* right = f x up_world, up = right x f (the bake's camera axes) */
		right[0] = f[1]; right[1] = -f[0]; right[2] = 0.0f;
	}
	else
	{
		right[0] = 0.0f; right[1] = f[2]; right[2] = -f[1];
	}
	norm3( right );
	up[0] = right[1] * f[2] - right[2] * f[1];
	up[1] = right[2] * f[0] - right[0] * f[2];
	up[2] = right[0] * f[1] - right[1] * f[0];
	for( k = 0; k < 4; k++ )
	{
		out[k][0] = c[0] + right[0] * sx[k] * hw + up[0] * sz[k] * hh;
		out[k][1] = c[1] + right[1] * sx[k] * hw + up[1] * sz[k] * hh;
		out[k][2] = c[2] + right[2] * sx[k] * hw + up[2] * sz[k] * hh;
	}
}

#ifdef GC_IMP_GX
void gc_imp_draw( const gc_imp_t *imp, const float corners[4][3], int frame, uint8_t alpha )
{
	float uv[4];
	int k;

	gc_imp_uv( imp, frame, uv );
	GX_Begin( GX_QUADS, GX_VTXFMT0, 4 );
	for( k = 0; k < 4; k++ )
	{
		GX_Position3f32( corners[k][0], corners[k][1], corners[k][2] );
		GX_Color4u8( 255, 255, 255, alpha );
		GX_TexCoord2f32( (k == 1 || k == 2) ? uv[2] : uv[0], (k >= 2) ? uv[3] : uv[1] );
	}
	GX_End();
}
#endif
