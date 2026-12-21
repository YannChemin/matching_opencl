/****************************************************************************
 *
 * MODULE:       libmatchcl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P3 device-profile benchmark: runs the GEMM, attention
 *               and convolution kernels on the real shapes of the three
 *               matchers (RoMa DINOv2 ViT-L, Efficient LoFTR, DISK) and
 *               prints the per-kernel time, bytes and FLOPs (GB/s,
 *               GFLOP/s) of MATCHCL_PROFILE_KERNELS=1. Run it once per
 *               kernel variant (profile=, precision=, device=) before
 *               switching a variant on; record the upower state next to
 *               every timing and benchmark on mains power only.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocl.h"
#include "ops.h"

static struct ocl_backend ocl;
static struct ops o;

static unsigned long long rng = 88172645463325252ULL;

static float urand(float lo, float hi)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng >> 17;
    return lo + (hi - lo) * (float)((rng >> 11) * (1.0 / 9007199254740992.0));
}

static cl_mem rand_buf(long n)
{
    float *v = malloc((size_t)n * sizeof(float));
    cl_mem m;
    long i;

    if (!v) {
        fprintf(stderr, "ops_bench: out of memory\n");
        exit(1);
    }
    for (i = 0; i < n; i++)
        v[i] = urand(-1, 1);
    m = ocl_upload(&ocl, v, (size_t)n * sizeof(float), "bench");
    free(v);
    return m;
}

/* C = act(0.5 * A op(B) + bias), the ops_linear contract on one
 * batch; bias NULL for none. */
static void bench_gemm(const char *what, int M, int N, int K, int transb,
                       int iters)
{
    long na = (long)M * K, nb = (long)N * K, nc = (long)M * N;
    cl_mem A = rand_buf(na), B = rand_buf(nb), C = rand_buf(nc);
    cl_mem bias = rand_buf(N);
    int i;

    printf("%-28s M=%d N=%d K=%d transb=%d x%d\n", what, M, N, K, transb,
           iters);
    for (i = 0; i < iters; i++)
        ops_linear(&o, M, K, N, A, 0, B, bias, C, 0, ACT_GELU, 0, 0);
    ocl_check(clFinish(ocl.queue), "clFinish");
    ocl_release(&A);
    ocl_release(&B);
    ocl_release(&C);
    ocl_release(&bias);
}

/* One scaled dot-product attention over nh heads of dimension d. */
static void bench_attention(int Nq, int Nk, int nh, int d, int iters)
{
    cl_mem Q = rand_buf((long)Nq * nh * d), K = rand_buf((long)Nk * nh * d);
    cl_mem V = rand_buf((long)Nk * nh * d), O = rand_buf((long)Nq * nh * d);
    int i;

    printf("%-28s Nq=%d Nk=%d nh=%d d=%d x%d\n", "attention", Nq, Nk, nh, d,
           iters);
    for (i = 0; i < iters; i++)
        ops_attention(&o, ops_mat(Q, 0, nh * d), ops_mat(K, 0, nh * d),
                      ops_mat(V, 0, nh * d), ops_mat(O, 0, nh * d), Nq, Nk, nh,
                      d, 1.0f / sqrtf((float)d), NULL);
    ocl_check(clFinish(ocl.queue), "clFinish");
    ocl_release(&Q);
    ocl_release(&K);
    ocl_release(&V);
    ocl_release(&O);
}

/* One 5x5 stride-1 padding-2 convolution, the DISK U-Net block. */
static void bench_conv5x5(int C, int H, int W, int K, int iters)
{
    struct conv_geom g = ops_geom(5, 1, 2);
    cl_mem in = rand_buf((long)C * H * W);
    cl_mem w = rand_buf((long)K * C * 25), b = rand_buf(K);
    cl_mem out = rand_buf((long)K * H * W);
    int i;

    printf("%-28s C=%d H=%d W=%d K=%d x%d\n", "conv5x5", C, H, W, K, iters);
    for (i = 0; i < iters; i++)
        ops_conv2d(&o, in, C, H, W, w, b, K, &g, NULL, NULL, NULL, ACT_NONE,
                   0, out);
    ocl_check(clFinish(ocl.queue), "clFinish");
    ocl_release(&in);
    ocl_release(&w);
    ocl_release(&b);
    ocl_release(&out);
}

/* One 1x1 convolution, the ELoFTR fusion projection. */
static void bench_conv1x1(int C, int HW, int K, int iters)
{
    cl_mem X = rand_buf((long)C * HW), W = rand_buf((long)K * C);
    cl_mem b = rand_buf(K), Y = rand_buf((long)K * HW);
    int i;

    printf("%-28s C=%d HW=%d K=%d x%d\n", "conv1x1", C, HW, K, iters);
    for (i = 0; i < iters; i++)
        ops_conv1x1(&o, X, 0, C, HW, W, b, K, Y, 0, ACT_NONE, 0);
    ocl_check(clFinish(ocl.queue), "clFinish");
    ocl_release(&X);
    ocl_release(&W);
    ocl_release(&b);
    ocl_release(&Y);
}

static void bench_layernorm(long rows, int C, int iters)
{
    cl_mem X = rand_buf(rows * C), Y = rand_buf(rows * C);
    cl_mem g = rand_buf(C), b = rand_buf(C);
    int i;

    printf("%-28s rows=%ld C=%d x%d\n", "layernorm", rows, C, iters);
    for (i = 0; i < iters; i++)
        ops_layernorm(&o, rows, C, X, Y, g, b, 1e-5f, ACT_NONE, 0);
    ocl_check(clFinish(ocl.queue), "clFinish");
    ocl_release(&X);
    ocl_release(&Y);
    ocl_release(&g);
    ocl_release(&b);
}

int main(int argc, char *argv[])
{
    struct ocl_opts opts;

    if (getenv("MATCHCL_PROFILE_KERNELS") == NULL ||
        strcmp(getenv("MATCHCL_PROFILE_KERNELS"), "0") == 0) {
        fprintf(stderr,
                "ops_bench: set MATCHCL_PROFILE_KERNELS=1 to time the "
                "kernels\n");
        return 1;
    }
    memset(&opts, 0, sizeof(opts));
    opts.device = argc > 1 ? argv[1] : "auto";
    opts.platform = argc > 2 ? argv[2] : NULL;
    opts.profile = argc > 3 ? argv[3] : NULL;
    opts.fp16w = argc > 4 ? ocl_parse_precision(argv[4]) : 0;
    ocl_init(&ocl, &opts);
    printf("device: %s [%s], profile %s (%s), weights %s\n", ocl.device_name,
           ocl.platform_name, ocl_arch_name(ocl.arch), ocl.arch_why,
           ocl.fp16w ? "fp16" : "fp32");
    ops_init(&o, &ocl);

    /* RoMa, DINOv2 ViT-L/14 on a 560 px coarse tile: 1600 tokens of
     * 1024, MLP ratio 4, 16 heads of 64. */
    bench_gemm("roma qkv", 1600, 3 * 1024, 1024, 1, 30);
    bench_gemm("roma proj", 1600, 1024, 1024, 1, 30);
    bench_gemm("roma fc1", 1600, 4 * 1024, 1024, 1, 30);
    bench_gemm("roma fc2", 1600, 1024, 4 * 1024, 1, 30);
    bench_attention(1600, 1600, 16, 64, 20);
    bench_layernorm(1600, 1024, 30);
    /* RoMa refiner on the 9x9 scale: small products, the generic GEMM
     * kernel (M < 128). */
    bench_gemm("roma refiner small", 81, 256, 128, 1, 100);
    /* Efficient LoFTR local feature transformer: 1024 coarse tokens of
     * 256, MLP 512, 4 heads of 64. */
    bench_gemm("eloftr qkv", 1024, 256, 256, 1, 50);
    bench_gemm("eloftr fc1", 1024, 512, 512, 1, 50);
    bench_gemm("eloftr fc2", 1024, 256, 512, 1, 50);
    bench_attention(1024, 1024, 4, 64, 20);
    /* DISK U-Net: the 64 -> 64 5x5 block at 128 x 128 and the 256 ->
     * 256 1x1 fusion of ELoFTR. */
    bench_conv5x5(64, 128, 128, 64, 10);
    bench_conv1x1(256, 64 * 64, 256, 10);

    ops_report();
    ops_free(&o);
    ocl_free(&ocl);
    return 0;
}