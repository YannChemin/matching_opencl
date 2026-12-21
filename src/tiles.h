/* SPDX-License-Identifier: Unlicense */

/* Tile geometry and the tile loop, without GRASS: the addon's region
 * tiling (main.c's tile_size / tile_overlap, step = tile - overlap) as
 * the library's tiles.c. Matches come back in whole-region pixels, and
 * the duplicates the overlapping tiles produce for the same scene point
 * are merged there, the match deeper inside its tile winning. */

#ifndef MATCHCL_TILES_H
#define MATCHCL_TILES_H

#include "matcher.h"

struct tiles_plan {
    int img_w, img_h; /* The region, in cells. */
    int tile;         /* Tile side, rounded up to the matcher's multiple. */
    int overlap;      /* Shared side between neighbours, 0 .. tile/2 - 1. */
    int step;         /* tile - overlap: the tiles' origin spacing. */
    int ntx, nty;     /* Tiles per side. */
    int ntiles;       /* ntx * nty. */
};

/* Plan the tiling of an img_w x img_h region into tiles of tile x tile
 * cells with overlap cells shared between neighbours (0 <= overlap <
 * tile / 2), tile rounded up to a multiple (the matcher's). Fatal when
 * a size or the overlap is out of range, as the addon's options are. */
void tiles_plan_init(struct tiles_plan *p, int img_w, int img_h, int tile,
                     int overlap, int multiple);

/* The rectangle of tile i (row-major, i = ty * ntx + tx) in region
 * cells: its top-left corner and its size. The last tile of a row or
 * column ends on the region's edge: its origin shifts back so the tile
 * keeps its full size (the addon's rule, main.c); a region no longer
 * than one tile is its own single tile. */
void tiles_rect(const struct tiles_plan *p, int i, int *x0, int *y0, int *w,
                int *h);

struct tiles_opts {
    /* The radius, in cells, within which two matches of different
     * tiles are taken to be the same scene point and merged into the
     * one deeper inside its tile. 0 is the default: max(2, overlap /
     * 8), and off when overlap = 0 (nothing asked to merge); a
     * negative value keeps every match; an explicit positive radius
     * applies even when overlap = 0, since the last tile shifts back
     * to the region's edge and can still overlap its neighbour. */
    int dedup_radius;
};

/* One tile of work: append the tile's matches, in the tile's own cell
 * coordinates, to ml (which starts empty); return how many were
 * appended, negative to fail the run. */
typedef int (*tiles_fn)(void *user, int i, int x0, int y0, int w, int h,
                        struct match_list *ml);

/* Run fn over every tile, row-major, shift the matches into region
 * pixels, merge the duplicates in the overlaps, and append what is
 * left to out in tile order. Owns the PG_MATCH progress stage (one
 * begin for the whole loop); fn reports its own PG_TILE stage. */
void tiles_run(const struct tiles_plan *p, const struct tiles_opts *o,
               tiles_fn fn, void *user, struct match_list *out);

#endif /* MATCHCL_TILES_H */