/* Host harness for gc_imposter.c, run by GxBake's tests.
 *   test_gc_imposter info FILE              layout cols rows frame_w frame_h atlas_w atlas_h yaws grid pitches world_w world_h cx cy cz gutter
 *   test_gc_imposter pick FILE X Y Z ...    per direction: "a b t"
 *   test_gc_imposter uv FILE                u0 v0 u1 v1 per frame
 *   test_gc_imposter corners FILE OX OY OZ YAW CX CY CZ
 *   test_gc_imposter draw FILE FRAME        (built with -DGC_IMP_GX against a recording stub)
 * Exit status 1 when the file is rejected.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gc_imposter.h"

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

int main( int argc, char **argv )
{
	size_t len;
	uint8_t *in;
	gc_imp_t imp;
	gc_imp_pick_t p;
	float d[3], o[3], cam[3], q[4][3], uv[4];
	int i, k;

	if( argc < 3 || !(in = slurp( argv[2], &len )))
		return 2;
	if( gc_imp_parse( in, len, &imp ))
		return 1;
	if( !strcmp( argv[1], "info" ))
	{
		printf( "%d %d %d %d %d %d %d %d %d %d %.4f %.4f %.4f %.4f %.4f %d\n", imp.layout, imp.cols, imp.rows, imp.frame_w,
			imp.frame_h, imp.atlas_w, imp.atlas_h, imp.yaws, imp.grid, imp.pitches, imp.world_w, imp.world_h,
			imp.centre[0], imp.centre[1], imp.centre[2], imp.gutter );
		return 0;
	}
	if( !strcmp( argv[1], "pick" ))
	{
		for( i = 3; i + 2 < argc; i += 3 )
		{
			d[0] = (float)atof( argv[i] ); d[1] = (float)atof( argv[i + 1] ); d[2] = (float)atof( argv[i + 2] );
			gc_imp_pick( &imp, d, &p );
			printf( "%d %d %.5f\n", p.a, p.b, p.t );
		}
		return 0;
	}
	if( !strcmp( argv[1], "uv" ))
	{
		for( i = 0; i < gc_imp_frames( &imp ); i++ )
		{
			gc_imp_uv( &imp, i, uv );
			printf( "%.6f %.6f %.6f %.6f\n", uv[0], uv[1], uv[2], uv[3] );
		}
		return 0;
	}
	if( !strcmp( argv[1], "corners" ) && argc >= 10 )
	{
		for( k = 0; k < 3; k++ ) { o[k] = (float)atof( argv[3 + k] ); cam[k] = (float)atof( argv[7 + k] ); }
		gc_imp_corners( &imp, o, (float)atof( argv[6] ), cam, q );
		for( k = 0; k < 4; k++ )
			printf( "%.4f %.4f %.4f\n", q[k][0], q[k][1], q[k][2] );
		return 0;
	}
#ifdef GC_IMP_GX
	if( !strcmp( argv[1], "draw" ) && argc >= 4 )
	{
		o[0] = o[1] = o[2] = 0.0f; cam[0] = 500.0f; cam[1] = 0.0f; cam[2] = 0.0f;
		gc_imp_corners( &imp, o, 0.0f, cam, q );
		gc_imp_draw( &imp, (const float (*)[3])q, atoi( argv[3] ), 255 );
		return 0;
	}
#endif
	return 2;
}
