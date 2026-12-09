/* B3: OpenMP construction of the CPR sampling grids (DESIGN 3.1), float64 maths.
 *
 * One call handles all angles of one window and fills
 *     world [A,S,N,N,3] float64   world position of every CPR voxel
 *     grid  [A,S,N,N,3] float32   normalised (x,y,z) coordinates for grid_sample
 *     valid [A,S,N,N]   uint8     voxel index inside the ROI
 *
 * The expressions mirror src/exactload/geometry.py term by term, so that with
 * IEEE-754 binary64 arithmetic and no FMA contraction the result is bit-identical
 * to the NumPy reference:
 *
 *   view_axes      n = c*Nrm + s*Bin                      (numpy: c*normals + s*binormals)
 *                  b = (-s)*Nrm + c*Bin                   (numpy: -s*normals + c*binormals)
 *   cpr_world      w = (C + o_j*n) + o_i*b                (left-to-right, one rounding per op)
 *   world_to_index rel = w - origin
 *                  idx_a = sum_k dinv[a][k]*rel[k]        (np.einsum; association order = sum_order,
 *                                                          see numerics.py: 0:(p0+p1)+p2 1:(p0+p2)+p1 2:(p1+p2)+p0)
 *                  idx_a = idx_a / spacing[a]
 *   build_grid64   ir_a = idx_a - roi_offset_xyz[a]
 *   normalise      g_a = (2.0*ir_a)/denom_a - 1.0,  denom_a = max(roi_size_a - 1, 1)
 *   float32 cast   (float)g_a                             (round to nearest even)
 *   valid_mask     all_a(ir_a >= 0 && ir_a <= roi_size_a - 1)
 *
 * Every product is assigned to its own variable before it is added so that a
 * compiler is only allowed to fuse multiply-adds when -ffp-contract=fast (the
 * "b3fma" build); the default build uses -ffp-contract=off.
 *
 * Parallelisation: collapse(4) over (angle, s, i, j); no shared writes.
 */
#include <stdint.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXL_EXPORT __declspec(dllexport)
#else
#define EXL_EXPORT __attribute__((visibility("default")))
#endif

#ifndef EXL_BUILD_FLAGS
#define EXL_BUILD_FLAGS "unknown"
#endif

EXL_EXPORT int exl_omp_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

#define EXL_STR2(x) #x
#define EXL_STR(x) EXL_STR2(x)

#ifdef __FMA__
#define EXL_FMA_INFO ";__FMA__=1"
#else
#define EXL_FMA_INFO ";__FMA__=0"
#endif
#ifdef _OPENMP
#define EXL_OMP_INFO ";_OPENMP=" EXL_STR(_OPENMP)
#else
#define EXL_OMP_INFO ";_OPENMP=none"
#endif

EXL_EXPORT const char *exl_build_info(void)
{
    return "flags=" EXL_BUILD_FLAGS EXL_FMA_INFO EXL_OMP_INFO;
}

static inline double sum3(double p0, double p1, double p2, int order)
{
    if (order == 0) return (p0 + p1) + p2;
    if (order == 1) return (p0 + p2) + p1;
    return (p1 + p2) + p0;
}

EXL_EXPORT void exl_build_grids(
    int n_angles, int S, int N, int sum_order,
    const double *centers,   /* [S][3] */
    const double *nrm,       /* [S][3] */
    const double *bin,       /* [S][3] */
    const double *cs,        /* [A][2] cos(theta), sin(theta) from NumPy */
    const double *offs,      /* [N]    (k - (N/2 - 0.5)) * step from NumPy */
    const double *origin,    /* [3] */
    const double *dinv,      /* [3][3] row-major, np.linalg.inv(direction) */
    const double *spacing,   /* [3] */
    const double *roi_off,   /* [3] ROI offset, xyz order */
    const double *roi_size,  /* [3] ROI size, xyz order */
    double *world, float *grid, uint8_t *valid)
{
    double denom[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        denom[k] = fmax(roi_size[k] - 1.0, 1.0);
        hi[k] = roi_size[k] - 1.0;
    }
    const long total_a = (long)S * N * N;

#pragma omp parallel for collapse(4) schedule(static)
    for (int a = 0; a < n_angles; ++a) {
        for (int s = 0; s < S; ++s) {
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    const double c = cs[2 * a], sn = cs[2 * a + 1];
                    const double nsn = -sn;
                    const double oj = offs[j], oi = offs[i];
                    double w[3], rel[3];
                    for (int k = 0; k < 3; ++k) {
                        const double Nk = nrm[3 * s + k], Bk = bin[3 * s + k];
                        const double t1 = c * Nk;
                        const double t2 = sn * Bk;
                        const double nk = t1 + t2;
                        const double t3 = nsn * Nk;
                        const double t4 = c * Bk;
                        const double bk = t3 + t4;
                        const double t5 = oj * nk;
                        const double t6 = centers[3 * s + k] + t5;
                        const double t7 = oi * bk;
                        w[k] = t6 + t7;
                        rel[k] = w[k] - origin[k];
                    }
                    const long flat = (long)a * total_a + ((long)s * N + i) * N + j;
                    int ok = 1;
                    for (int r = 0; r < 3; ++r) {
                        const double p0 = dinv[3 * r + 0] * rel[0];
                        const double p1 = dinv[3 * r + 1] * rel[1];
                        const double p2 = dinv[3 * r + 2] * rel[2];
                        const double e = sum3(p0, p1, p2, sum_order);
                        const double idx = e / spacing[r];
                        const double ir = idx - roi_off[r];
                        const double q = 2.0 * ir;
                        const double g = q / denom[r] - 1.0;
                        grid[3 * flat + r] = (float)g;
                        ok &= (ir >= 0.0) & (ir <= hi[r]);
                        world[3 * flat + r] = w[r];
                    }
                    valid[flat] = (uint8_t)ok;
                }
            }
        }
    }
}
