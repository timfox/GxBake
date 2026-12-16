/* gc_dl.c - see gc_dl.h. */
#include "gc_dl.h"

#include <string.h>

#define HEADER_BYTES 32
#define ATTR_BYTES 16
#define BATCH_BYTES 16

static uint16_t rd16( const uint8_t *p ) { return (uint16_t)( p[0] << 8 | p[1] ); }
static uint32_t rd32( const uint8_t *p ) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

static float rdf32( const uint8_t *p )
{
	uint32_t u = rd32( p );
	float f;

	memcpy( &f, &u, sizeof( f ));
	return f;
}

/* bytes of one stored value: GX comp type × components (colours: their own sizes) */
static unsigned value_bytes( const gc_dl_attr_t *a )
{
	static const unsigned num[5] = { 1, 1, 2, 2, 4 };	/* u8 s8 u16 s16 f32 */
	static const unsigned clr[6] = { 2, 3, 4, 2, 3, 4 };	/* rgb565 rgb8 rgbx8 rgba4 rgba6 rgba8 */

	if( a->attr == GC_DL_CLR0 )
		return a->comp < 6 ? clr[a->comp] : 0;
	if( a->comp > 4 )
		return 0;
	return num[a->comp] * ( a->attr == GC_DL_TEX0 ? 2u : 3u );
}

int gc_dl_parse( const uint8_t *blob, size_t size, gc_dl_t *out )
{
	unsigned i;
	size_t pos;

	if( !blob || size < HEADER_BYTES || memcmp( blob, "GXDL", 4 ) || rd16( blob + 4 ) < 1 || rd16( blob + 4 ) > 2 )
		return 0;
	memset( out, 0, sizeof( *out ));
	out->version = rd16( blob + 4 );
	out->flags = rd16( blob + 10 );
	out->blob = blob;
	out->size = size;
	out->vtxfmt = blob[6];
	out->nattr = blob[7];
	out->nbatch = rd16( blob + 8 );
	if( out->nattr == 0 || out->nattr > GC_DL_MAX_ATTRS || out->nbatch > GC_DL_MAX_BATCHES )
		return 0;
	for( i = 0; i < 3; i++ )
		out->offset[i] = rdf32( blob + 12 + 4 * i );
	pos = HEADER_BYTES;
	if( pos + (size_t)out->nattr * ATTR_BYTES + (size_t)out->nbatch * BATCH_BYTES > size )
		return 0;
	for( i = 0; i < out->nattr; i++, pos += ATTR_BYTES )
	{
		gc_dl_attr_t *a = &out->attr[i];
		const uint8_t *p = blob + pos;

		a->attr = p[0]; a->mode = p[1]; a->comp = p[2]; a->frac = p[3]; a->cnt = p[4]; a->stride = p[5];
		a->flags = rd16( p + 6 ); a->array_ofs = rd32( p + 8 ); a->entries = rd32( p + 12 );
		if( a->mode > GC_DL_INDEX16 || !value_bytes( a ) || value_bytes( a ) != a->stride )
			return 0;
		if(( a->flags & GC_DL_FLAG_WINDOW ) && ( out->version < 2 || a->mode != GC_DL_INDEX8 ))
			return 0;
		if( a->mode != GC_DL_DIRECT && !( a->flags & ( GC_DL_FLAG_OCT | GC_DL_FLAG_WINDOW )))
		{
			if( !a->entries || a->array_ofs % 32 || a->array_ofs > size
				|| (size_t)a->entries * a->stride > size - a->array_ofs )
				return 0;
		}
		if( a->mode == GC_DL_INDEX8 && a->entries > 256 )
			return 0;
	}
	for( i = 0; i < out->nbatch; i++, pos += BATCH_BYTES )
	{
		gc_dl_batch_t *b = &out->batch[i];
		const uint8_t *p = blob + pos;

		b->material = rd16( p ); b->dl_ofs = rd32( p + 4 ); b->dl_bytes = rd32( p + 8 ); b->triangles = rd32( p + 12 );
		if( b->dl_ofs % 32 || b->dl_bytes % 32 || b->dl_ofs > size || b->dl_bytes > size - b->dl_ofs )
			return 0;
	}
	if( out->version == 2 )
	{
		size_t n = (size_t)out->nbatch * out->nattr;

		if( pos + n * 8 > size )
			return 0;
		out->windows = blob + pos;
		for( i = 0; i < out->nbatch; i++ )
		{
			unsigned j;

			for( j = 0; j < out->nattr; j++ )
			{
				const uint8_t *w = out->windows + 8 * ( i * out->nattr + j );
				uint32_t ofs = rd32( w ), cnt = rd32( w + 4 );

				if( !( out->attr[j].flags & GC_DL_FLAG_WINDOW ))
					continue;
				if( !cnt || cnt > 256 || ofs % 32 || ofs > size || (size_t)cnt * out->attr[j].stride > size - ofs )
					return 0;
			}
		}
	}
	return 1;
}

void gc_dl_array( const gc_dl_t *dl, unsigned i, unsigned j, uint32_t *ofs, uint32_t *entries )
{
	const gc_dl_attr_t *a = &dl->attr[j];

	if(( a->flags & GC_DL_FLAG_WINDOW ) && dl->windows && i < dl->nbatch )
	{
		const uint8_t *w = dl->windows + 8 * ( i * dl->nattr + j );

		*ofs = rd32( w );
		*entries = rd32( w + 4 );
		return;
	}
	*ofs = a->array_ofs;
	*entries = a->flags & GC_DL_FLAG_OCT ? 256u : a->entries;
}

unsigned gc_dl_vertex_bytes( const gc_dl_t *dl )
{
	unsigned i, n = 0;

	for( i = 0; i < dl->nattr; i++ )
	{
		const gc_dl_attr_t *a = &dl->attr[i];

		n += a->mode == GC_DL_DIRECT ? a->stride : a->mode == GC_DL_INDEX8 ? 1u : a->mode == GC_DL_INDEX16 ? 2u : 0u;
	}
	return n;
}

long gc_dl_walk( const gc_dl_t *dl, unsigned bi )
{
	const uint8_t *p, *end;
	long tris = 0;
	unsigned i;
	uint32_t limit[GC_DL_MAX_ATTRS];

	if( bi >= dl->nbatch )
		return -1;
	for( i = 0; i < dl->nattr; i++ )
	{
		uint32_t ofs;

		gc_dl_array( dl, bi, i, &ofs, &limit[i] );
	}
	p = dl->blob + dl->batch[bi].dl_ofs;
	end = p + dl->batch[bi].dl_bytes;
	while( p < end )
	{
		unsigned op = p[0], prim, n, v;

		if( op == 0 )	/* GX_NOP */
		{
			p++;
			continue;
		}
		if( end - p < 3 )
			return -1;
		prim = op & 0xF8;
		n = rd16( p + 1 );
		p += 3;
		if( prim == 0x90 )	/* GX_TRIANGLES */
		{
			if( n % 3 )
				return -1;
			tris += n / 3;
		}
		else if( prim == 0x98 || prim == 0xA0 )	/* strip, fan */
		{
			if( n < 3 )
				return -1;
			tris += n - 2;
		}
		else
			return -1;
		for( v = 0; v < n; v++ )
		{
			for( i = 0; i < dl->nattr; i++ )
			{
				const gc_dl_attr_t *a = &dl->attr[i];
				uint32_t idx;

				if( a->mode == GC_DL_CONST )
					continue;
				if( a->mode == GC_DL_DIRECT )
				{
					if( (size_t)( end - p ) < a->stride )
						return -1;
					p += a->stride;
					continue;
				}
				if( (size_t)( end - p ) < ( a->mode == GC_DL_INDEX8 ? 1u : 2u ))
					return -1;
				idx = a->mode == GC_DL_INDEX8 ? p[0] : rd16( p );
				p += a->mode == GC_DL_INDEX8 ? 1 : 2;
				if( idx >= limit[i] )
					return -1;
			}
		}
	}
	return tris;
}

#ifdef GC_DL_GX
#include <ogc/gx.h>

void gc_dl_setup( const gc_dl_t *dl, const void *oct_table )
{
	unsigned i;

	GX_ClearVtxDesc();
	for( i = 0; i < dl->nattr; i++ )
	{
		const gc_dl_attr_t *a = &dl->attr[i];
		const uint8_t *val = dl->blob + a->array_ofs;

		if( a->mode == GC_DL_CONST )
		{
			if( a->attr == GC_DL_CLR0 )	/* one colour for the model: the channel's material register */
			{
				GXColor c;

				c.r = val[0]; c.g = val[1]; c.b = val[2]; c.a = 255;
				if( a->comp == 0 )	/* rgb565 */
				{
					uint16_t w = rd16( val );

					c.r = (uint8_t)(( w >> 11 ) << 3 | ( w >> 13 ));
					c.g = (uint8_t)(( w >> 5 & 63 ) << 2 | ( w >> 9 & 3 ));
					c.b = (uint8_t)(( w & 31 ) << 3 | ( w >> 2 & 7 ));
				}
				GX_SetChanMatColor( GX_COLOR0A0, c );
			}
			/* a const TEX0: one texcoord for every vertex (an untextured mesh); the caller's
			 * texgen can use GX_TG_POS with a zero matrix whose translation is that value */
			continue;
		}
		GX_SetVtxDesc( a->attr, a->mode );
		GX_SetVtxAttrFmt( dl->vtxfmt, a->attr, a->cnt, a->comp, a->frac );
		if( a->mode != GC_DL_DIRECT && !( a->flags & GC_DL_FLAG_WINDOW ))	/* windows: set per batch */
		{
			if( a->flags & GC_DL_FLAG_OCT )
				GX_SetArray( a->attr, (void *)oct_table, 3 );
			else
				GX_SetArray( a->attr, (void *)val, a->stride );
		}
	}
	GX_InvVtxCache();
}

void gc_dl_draw( const gc_dl_t *dl, unsigned i )
{
	unsigned j;

	if( i >= dl->nbatch || !dl->batch[i].dl_bytes )
		return;
	for( j = 0; j < dl->nattr; j++ )	/* windows: this batch's own small arrays */
	{
		if( dl->attr[j].flags & GC_DL_FLAG_WINDOW )
		{
			uint32_t ofs, n;

			gc_dl_array( dl, i, j, &ofs, &n );
			GX_SetArray( dl->attr[j].attr, (void *)( dl->blob + ofs ), dl->attr[j].stride );
		}
	}
	GX_CallDispList( (void *)( dl->blob + dl->batch[i].dl_ofs ), dl->batch[i].dl_bytes );
}
#endif
