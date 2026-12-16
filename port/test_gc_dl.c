/* Host harness for gc_dl.c, run by GxBake's tests.
 *   test_gc_dl walk FILE    prints "vtxfmt nattr nbatch vertex_bytes flags", then per batch "material triangles walked"
 *   test_gc_dl setup FILE   (built with -DGC_DL_GX against a recording stub) runs gc_dl_setup and draws every batch
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gc_dl.h"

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
	static gc_dl_t dl;
	size_t len;
	uint8_t *in;
	unsigned i;

	if( argc < 3 || !( in = slurp( argv[2], &len )))
		return 2;
	if( !gc_dl_parse( in, len, &dl ))
	{
		printf( "bad\n" );
		return 1;
	}
	if( !strcmp( argv[1], "walk" ))
	{
		printf( "%u %u %u %u %u\n", dl.vtxfmt, dl.nattr, dl.nbatch, gc_dl_vertex_bytes( &dl ), dl.flags );
		for( i = 0; i < dl.nbatch; i++ )
			printf( "%u %lu %ld\n", dl.batch[i].material, (unsigned long)dl.batch[i].triangles, gc_dl_walk( &dl, i ));
		return 0;
	}
#ifdef GC_DL_GX
	if( !strcmp( argv[1], "setup" ))
	{
		static const signed char oct[256 * 3] = { 0 };

		gc_dl_setup( &dl, oct );
		for( i = 0; i < dl.nbatch; i++ )
			gc_dl_draw( &dl, i );
		return 0;
	}
#endif
	return 2;
}
