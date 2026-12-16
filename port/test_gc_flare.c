/* Host harness for gc_flare.c, run by GxBake's tests.
 *   test_gc_flare layout FILE SW SH VIS LX LY [LX LY ...]
 *       per light: "n" then one line per quad: shape x y hw hh angle r g b a
 *   test_gc_flare corners FILE SW SH LX LY   the four corners of each quad
 *   test_gc_flare draw FILE SW SH LX LY      (built with -DGC_FLARE_GX against a recording stub)
 * Exit status 1 when the file is rejected.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gc_flare.h"

static uint8_t *slurp( const char *path, size_t *len )
{
	FILE *f = fopen( path, "rb" );
	uint8_t *buf;
	long n;

	if( !f ) return NULL;
	fseek( f, 0, SEEK_END ); n = ftell( f ); fseek( f, 0, SEEK_SET );
	buf = (uint8_t *)malloc( n ? (size_t)n : 1 );
	if( buf && fread( buf, 1, (size_t)n, f ) != (size_t)n ) { free( buf ); buf = NULL; }
	fclose( f );
	*len = (size_t)n;
	return buf;
}

#ifdef GC_FLARE_GX
static void bind( int shape, void *user ) { (void)user; printf( "bind %d\n", shape ); }
#endif

int main( int argc, char **argv )
{
	size_t len;
	uint8_t *in;
	gc_flare_t fl;
	gc_flare_quad_t q[256];
	float sw, sh, vis;
	int i, k, n;

	if( argc < 3 || !(in = slurp( argv[2], &len )))
		return 2;
	if( gc_flare_parse( in, len, &fl ))
		return 1;
	if( !strcmp( argv[1], "info" ))
	{
		printf( "%d %d %.6f %.6f\n", fl.count, fl.shapes, fl.fade_edge, fl.base_size );
		return 0;
	}
	if( argc < 7 )
		return 2;
	sw = (float)atof( argv[3] );
	sh = (float)atof( argv[4] );
	if( !strcmp( argv[1], "layout" ))
	{
		vis = (float)atof( argv[5] );
		for( i = 6; i + 1 < argc; i += 2 )
		{
			n = gc_flare_layout( &fl, (float)atof( argv[i] ), (float)atof( argv[i + 1] ), sw, sh, vis, q, 256 );
			printf( "%d\n", n );
			for( k = 0; k < n; k++ )
				printf( "%d %.4f %.4f %.4f %.4f %.6f %.6f %.6f %.6f %.6f\n", q[k].shape, q[k].x, q[k].y, q[k].hw, q[k].hh,
					q[k].angle, q[k].rgba[0], q[k].rgba[1], q[k].rgba[2], q[k].rgba[3] );
		}
		return 0;
	}
	n = gc_flare_layout( &fl, (float)atof( argv[5] ), (float)atof( argv[6] ), sw, sh, 1.0f, q, 256 );
	if( !strcmp( argv[1], "corners" ))
	{
		for( k = 0; k < n; k++ )
		{
			float xy[8];
			gc_flare_corners( &q[k], xy );
			printf( "%.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", xy[0], xy[1], xy[2], xy[3], xy[4], xy[5], xy[6], xy[7] );
		}
		return 0;
	}
#ifdef GC_FLARE_GX
	if( !strcmp( argv[1], "draw" ))
	{
		gc_flare_draw( q, n, -1.0f, bind, NULL );
		return 0;
	}
#endif
	return 2;
}
