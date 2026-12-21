/* SPDX-License-Identifier: Unlicense */

/* Turning a dense match field into the matches to estimate on, the way
 * RoMa samples them (romatch's RegressionMatcher.sample, verified
 * against ~/dev/RoMa): certainty-weighted draws without replacement,
 * optionally balanced over the image by a KDE of the drawn matches.
 * The draws come from a fixed seed, so a sample repeats. */

#ifndef MATCHCL_SAMPLE_H
#define MATCHCL_SAMPLE_H

struct sample_opts {
    /* Matches to return (default 5000, the figure geovision asks RoMa
     * for); at most the number of candidates. */
    int num;
    /* Drop candidates whose certainty is below this, before anything
     * else (default 0: none). */
    double min_cert;
    /* Certainties above this saturate to 1 in the balanced mode
     * (default 0.05, RoMa's sample_thresh); the weighted mode ignores
     * it. */
    double thresh;
    /* 1 runs RoMa's balanced mode: saturate, draw 4 x num by certainty,
     * down-weight the KDE-dense and suppress the isolated, draw num.
     * 0 (the default) draws num by certainty alone, which is what
     * RoMa's sample() reduces to in its other sample modes. */
    int balanced;
    /* The KDE bandwidth, in coordinates normalised to 0..1 per axis
     * (default 0.1, RoMa's std). */
    double kde_std;
    /* Take the KDE references every kde_down-th drawn match (default
     * 8, TinyMatcher's CPU figure; 1 is the full pairwise RoMa does on
     * the GPU, 4 x num squared distance evaluations). */
    int kde_down;
    /* The draw seed (default fixed, so a sample repeats). */
    unsigned seed;
};

/* Fill o with the defaults above. */
void sample_opts_init(struct sample_opts *o);

/* Pick from n candidate points (the dense field's cells with a match:
 * x1, y1 in the image, x2, y2 in the reference, cert in 0..1; the
 * coordinate arrays may be NULL unless o->balanced) the o->num
 * matches, and write their original indices, ascending, to idx (of
 * capacity n) and their number to *n_out. The draws are weighted
 * without replacement from a splitmix64 stream seeded with o->seed:
 * the same input and options give the same indices. All-zero
 * certainties select nothing, with a warning. */
void mc_sample(int n, const float *x1, const float *y1, const float *x2,
               const float *y2, const float *cert,
               const struct sample_opts *o, int *idx, int *n_out);

/* The balancing KDE on its own: the Gaussian density of n points given
 * as n rows of four coordinates (x1, y1, x2, y2), each axis normalised
 * to 0..1 over the point set, against the references taken every
 * down-th row (down >= 1): density[i] sums exp(-d2 / (2 std^2)) over
 * the normalised references, d2 the squared four-dimensional distance.
 * What mc_sample's balanced mode ranks by; exposed for the tests'
 * comparison with RoMa's formula. */
void mc_sample_kde(int n, const float *pts, double std, int down,
                   double *density);

#endif /* MATCHCL_SAMPLE_H */