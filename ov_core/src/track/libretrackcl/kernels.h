/*
 * LibreTrackCL: an open-source OpenCL feature tracker for OpenVINS.
 * Copyright (C) 2025-2026 Joao Leonardo Silva Cotta
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef LIBRETRACKCL_KERNELS_H
#define LIBRETRACKCL_KERNELS_H

namespace libretrackcl {

/// OpenCL C 1.2 (the baseline every platform offers: Apple, Adreno, Intel, NVIDIA, AMD, PoCL).
/// Built with -DWG=64 (threads per tracked point, as 8 x 8), -DGRID=<window pixels per thread
/// and axis> and -DMAX_WIN=<largest window side, at most 8 * GRID>.
///
/// Images are CL_R / CL_UNORM_INT8 (values read as floats in [0, 1]); every sub-pixel sample is
/// an exact float bilinear interpolation of nearest reads, never the sampler's fixed-point
/// filtering, so a track converges to the same precision on every device.
static const char *const kKernelSource = R"CLC(
__constant sampler_t nearest = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

inline int reflect101(int i, int n) {
  // OpenCV's BORDER_REFLECT_101: -1 -> 1, n -> n - 2
  if (n == 1)
    return 0;
  while (i < 0 || i >= n)
    i = i < 0 ? -i : 2 * n - 2 - i;
  return i;
}

/// One pyramid level: the 5x5 Gaussian [1 4 6 4 1] x [1 4 6 4 1] / 256 sampled every second
/// pixel, with reflect-101 borders -- cv::pyrDown.
__kernel void pyr_down(__read_only image2d_t src, __write_only image2d_t dst) {
  const int x = get_global_id(0), y = get_global_id(1);
  const int2 out = get_image_dim(dst);
  if (x >= out.x || y >= out.y)
    return;
  const int2 in = get_image_dim(src);
  const float w[5] = {1.f, 4.f, 6.f, 4.f, 1.f};
  float sum = 0.f;
  for (int j = -2; j <= 2; ++j) {
    const int sy = reflect101(2 * y + j, in.y);
    float row = 0.f;
    for (int i = -2; i <= 2; ++i)
      row += w[i + 2] * read_imagef(src, nearest, (int2)(reflect101(2 * x + i, in.x), sy)).x;
    sum += w[j + 2] * row;
  }
  write_imagef(dst, (int2)(x, y), (float4)(sum * (1.f / 256.f), 0.f, 0.f, 0.f));
}

/// Sums `count` per-thread values per slot over the work-group; red[j * WG] then holds slot j's
/// total, visible to every thread. Every thread must call it (it contains barriers).
inline void reduce(__local float *red, int count, int lid) {
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int stride = WG / 2; stride > 0; stride >>= 1) {
    if (lid < stride)
      for (int j = 0; j < count; ++j)
        red[j * WG + lid] += red[j * WG + lid + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

/// Solves the symmetric positive-definite H x = g (n <= 4) by Cholesky; false if not SPD.
inline int solve_spd(float H[4][4], float g[4], int n, float x[4]) {
  float L[4][4];
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) {
      float s = H[i][j];
      for (int k = 0; k < j; ++k)
        s -= L[i][k] * L[j][k];
      if (i == j) {
        if (!(s > 1e-20f))
          return 0;
        L[i][i] = sqrt(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  float y[4];
  for (int i = 0; i < n; ++i) {
    float s = g[i];
    for (int k = 0; k < i; ++k)
      s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }
  for (int i = n - 1; i >= 0; --i) {
    float s = y[i];
    for (int k = i + 1; k < n; ++k)
      s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return 1;
}

// ---- Sparse pyramidal Lucas-Kanade: one work-group per point, the whole pyramid and the
// forward-backward check in one dispatch (points are independent; only levels are sequential).

// OpenCL 1.2 has no image arrays: a pyramid is passed as eight images, and helpers pick a level
// with a switch that is uniform across the work-group.
#define LEVELS8(I) __read_only image2d_t I##0, __read_only image2d_t I##1, __read_only image2d_t I##2, \
  __read_only image2d_t I##3, __read_only image2d_t I##4, __read_only image2d_t I##5, __read_only image2d_t I##6, \
  __read_only image2d_t I##7
#define PASS8(I) I##0, I##1, I##2, I##3, I##4, I##5, I##6, I##7

inline float level_pixel(int l, LEVELS8(I), int x, int y) {
  const int2 c = (int2)(x, y);
  switch (l) {
  case 0: return read_imagef(I0, nearest, c).x;
  case 1: return read_imagef(I1, nearest, c).x;
  case 2: return read_imagef(I2, nearest, c).x;
  case 3: return read_imagef(I3, nearest, c).x;
  case 4: return read_imagef(I4, nearest, c).x;
  case 5: return read_imagef(I5, nearest, c).x;
  case 6: return read_imagef(I6, nearest, c).x;
  default: return read_imagef(I7, nearest, c).x;
  }
}

inline int2 level_dim(int l, LEVELS8(I)) {
  switch (l) {
  case 0: return get_image_dim(I0);
  case 1: return get_image_dim(I1);
  case 2: return get_image_dim(I2);
  case 3: return get_image_dim(I3);
  case 4: return get_image_dim(I4);
  case 5: return get_image_dim(I5);
  case 6: return get_image_dim(I6);
  default: return get_image_dim(I7);
  }
}

inline float level_bilinear(int l, LEVELS8(I), float2 c) {
  const float2 f = floor(c);
  const int x = (int)f.x, y = (int)f.y;
  const float ax = c.x - f.x, ay = c.y - f.y;
  const float top = mix(level_pixel(l, PASS8(I), x, y), level_pixel(l, PASS8(I), x + 1, y), ax);
  const float bottom = mix(level_pixel(l, PASS8(I), x, y + 1), level_pixel(l, PASS8(I), x + 1, y + 1), ax);
  return mix(top, bottom, ay);
}

/// Tracks the point at p0 (level-0 pixels) of pyramid A into pyramid B, coarse to fine down to
/// level `finest`, starting from the guess in *q_io (level-0 pixels). Every thread of the group
/// must call it; returns 1 if the point is tracked (*q_io then holds it in level-0 pixels,
/// *residual the mean |r| at the finest level). finest = 1 skips full resolution: the level-1
/// estimate, scaled by 2, is the result (a quarter of the pixels, about twice the error).
///
/// Residual r = B(q + o) - alpha * T(o) - beta over the window. With photometric = 0, alpha = 1
/// and beta = 0: cv::calcOpticalFlowPyrLK's model and iteration (Scharr template gradients, the
/// same stopping and oscillation rules), so a track lands where OpenCV's does. Otherwise the
/// photometric terms are estimated coarse to fine, so a track survives exposure and gain changes:
///  - above finest + 1: translation and bias (a gain is poorly determined far from the solution,
///    where it can absorb the mismatch instead of moving the window);
///  - at finest + 1: translation, gain and bias, over a window covering four times the area;
///  - at finest: classic KLT first. Gain and bias cost variance there (the same whether solved
///    for or normalized away), so they are added -- solving all four again from the coarser
///    estimate -- only where a score test finds them significant at the 1% level and at least a
///    5% gain or 5 gray levels, or where classic KLT loses the point. (Smaller apparent changes
///    are what bilinear interpolation's own smoothing produces on fine texture at half-pixel
///    offsets.) A window whose brightness did not change is thus tracked as without the model.
/// Gauss-Newton with the template's Scharr gradients (the inverse-compositional Hessian for the
/// translation block), like OpenCV. A degenerate window, or one that leaves the image, is lost at
/// the finest level and skipped at the coarser ones, like OpenCV.
inline int lk_pyramid(LEVELS8(A), LEVELS8(B), const int levels, const int finest, const float2 p0, float2 *q_io,
                      __local float *P, __local float *red, const int half_win, const int iterations, const float epsilon,
                      const float min_eigen, const int photometric, float *residual) {
  // OpenCV's pyrlk.cl layout: 8x8 threads, each owning a GRID x GRID block of window pixels
  // (x = tx + 8 i, y = ty + 8 j) whose template values and gradients stay in registers; every
  // thread solves the same small system from the reduced sums, so no broadcast barrier is needed.
  const int lid = get_local_id(0), tx = lid % 8, ty = lid / 8;
  const int win = 2 * half_win + 1, n = win * win, pw = win + 2;
  float2 q = *q_io; // level-0 pixels
  float alpha = 1.f, beta = 0.f;
  for (int level = levels - 1; level >= finest; --level) {
    const float scale = 1.f / (float)(1 << level);
    const int at_bottom = level == finest;
    const int2 dim_a = level_dim(level, PASS8(A)), dim_b = level_dim(level, PASS8(B));
    const float2 p = p0 * scale;
    if (p.x < -half_win || p.y < -half_win || p.x > dim_a.x - 1 + half_win || p.y > dim_a.y - 1 + half_win) {
      if (at_bottom)
        return 0; // uniform: every thread computed the same p
      continue;
    }
    // template with a one-pixel border, read cooperatively
    barrier(CLK_LOCAL_MEM_FENCE); // P may still be read by the previous level's threads
    for (int k = lid; k < pw * pw; k += WG)
      P[k] = level_bilinear(level, PASS8(A), p + (float2)((float)(k % pw - half_win - 1), (float)(k / pw - half_win - 1)));
    barrier(CLK_LOCAL_MEM_FENCE);
    // this thread's pixels: template, Scharr gradients, and the window sums the Hessian needs
    float T[GRID][GRID], GXr[GRID][GRID], GYr[GRID][GRID];
    float s[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < GRID; ++j)
      for (int i = 0; i < GRID; ++i) {
        const int x = tx + 8 * i, y = ty + 8 * j;
        T[j][i] = GXr[j][i] = GYr[j][i] = 0.f;
        if (x >= win || y >= win)
          continue;
        const int c = (y + 1) * pw + x + 1;
        const float t = P[c];
        // Scharr [3 10 3] across, central difference along, scaled to unit-pixel derivatives
        const float gx = (3.f * (P[c - pw + 1] - P[c - pw - 1]) + 10.f * (P[c + 1] - P[c - 1]) + 3.f * (P[c + pw + 1] - P[c + pw - 1])) *
                         (1.f / 32.f);
        const float gy = (3.f * (P[c + pw - 1] - P[c - pw - 1]) + 10.f * (P[c + pw] - P[c - pw]) + 3.f * (P[c + pw + 1] - P[c - pw + 1])) *
                         (1.f / 32.f);
        T[j][i] = t;
        GXr[j][i] = gx;
        GYr[j][i] = gy;
        s[0] += gx * gx;
        s[1] += gx * gy;
        s[2] += gy * gy;
        s[3] += gx * t;
        s[4] += gy * t;
        s[5] += gx;
        s[6] += gy;
        s[7] += t * t;
        s[8] += t;
      }
    for (int k = 0; k < 9; ++k)
      red[k * WG + lid] = s[k];
    reduce(red, 9, lid);
    const float Sxx = red[0], Sxy = red[WG], Syy = red[2 * WG], SxT = red[3 * WG], SyT = red[4 * WG];
    const float Sx = red[5 * WG], Sy = red[6 * WG], STT = red[7 * WG], ST = red[8 * WG];
    // trackable? smallest eigenvalue of the per-pixel gradient matrix
    const float min_eig = 0.5f * (Sxx + Syy - sqrt((Sxx - Syy) * (Sxx - Syy) + 4.f * Sxy * Sxy)) / (float)n;
    if (!(min_eig >= min_eigen)) {
      if (at_bottom)
        return 0;
      continue;
    }
    float2 ql = q * scale;
    const float2 q_coarse = ql;
    const float alpha_coarse = alpha, beta_coarse = beta;
    // photometric unknowns of the first pass (see above); the finest level starts as classic KLT
    int photo_dof = !photometric || at_bottom ? 0 : level <= finest + 1 ? 2 : 1;
    if (at_bottom) {
      alpha = 1.f;
      beta = 0.f;
    }
    float e_mean = 0.f;
    int lost = 0, pass = 0, it = 0;
    float2 prev_step = (float2)(0.f, 0.f);
    // One loop for both passes (Apple's OpenCL-to-Metal translator rejects barriers in nested loops).
    while (1) {
      int stop = 0; // this pass is over: converged, oscillating, out of iterations, or lost
      float sum_tr = 0.f, sum_r = 0.f, sum_rr = 0.f;
      if (ql.x < -half_win || ql.y < -half_win || ql.x > dim_b.x - 1 + half_win || ql.y > dim_b.y - 1 + half_win) {
        lost = at_bottom; // uniform: every thread holds the same ql
        stop = 1;
      } else {
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f, e = 0.f, rr = 0.f;
        for (int j = 0; j < GRID; ++j)
          for (int i = 0; i < GRID; ++i) {
            const int x = tx + 8 * i, y = ty + 8 * j;
            if (x >= win || y >= win)
              continue;
            const float r = level_bilinear(level, PASS8(B), ql + (float2)((float)(x - half_win), (float)(y - half_win))) - alpha * T[j][i] - beta;
            b0 += GXr[j][i] * r;
            b1 += GYr[j][i] * r;
            b2 += T[j][i] * r;
            b3 += r;
            e += fabs(r);
            rr += r * r;
          }
        barrier(CLK_LOCAL_MEM_FENCE); // every thread has read the previous sums
        red[lid] = b0;
        red[WG + lid] = b1;
        red[2 * WG + lid] = b2;
        red[3 * WG + lid] = b3;
        red[4 * WG + lid] = e;
        red[5 * WG + lid] = rr;
        reduce(red, 6, lid);
        e_mean = red[4 * WG] / (float)n;
        sum_tr = red[2 * WG];
        sum_r = red[3 * WG];
        sum_rr = red[5 * WG];
        // every thread solves the same system: identical inputs, identical results
        float H[4][4], g[4], d[4] = {0.f, 0.f, 0.f, 0.f};
        int dof = 2;
        const float a = alpha;
        H[0][0] = a * a * Sxx; H[1][0] = a * a * Sxy; H[1][1] = a * a * Syy;
        g[0] = -a * red[0]; g[1] = -a * red[WG];
        if (photo_dof == 1) {
          // translation and bias (gain held): r_i = B(q + o_i) - alpha T_i - beta
          H[2][0] = -a * Sx; H[2][1] = -a * Sy; H[2][2] = (float)n * (1.f + 1e-4f);
          g[2] = sum_r;
          dof = 3;
        } else if (photo_dof == 2) {
          // dr/dq ~ alpha grad T_i, dr/dalpha = -T_i, dr/dbeta = -1
          H[2][0] = -a * SxT; H[2][1] = -a * SyT; H[2][2] = STT + 1e-4f * (float)n;
          H[3][0] = -a * Sx;  H[3][1] = -a * Sy;  H[3][2] = ST;  H[3][3] = (float)n * (1.f + 1e-4f);
          g[2] = sum_tr; g[3] = sum_r;
          dof = 4;
        }
        if (!solve_spd(H, g, dof, d)) {
          lost = at_bottom; // degenerate: lost at the finest level, kept above
          stop = 1;
        } else {
          const float2 step = (float2)(d[0], d[1]);
          ql += step;
          if (dof == 3) {
            beta += d[2];
          } else if (dof == 4) {
            alpha += d[2];
            beta += d[3];
          }
          if (dot(step, step) <= epsilon * epsilon) {
            stop = 1;
          } else if (it > 0 && fabs(step.x + prev_step.x) < 0.01f && fabs(step.y + prev_step.y) < 0.01f) {
            ql -= 0.5f * step; // oscillating across the minimum (this step undoes the last): settle midway, as OpenCV does
            stop = 1;
          }
          prev_step = step;
        }
      }
      if (!stop && ++it < iterations)
        continue;
      if (pass > 0 || !at_bottom || !photometric)
        break;
      // Classic KLT has converged at the finest level: do gain and bias explain the residuals?
      // Score (Lagrange multiplier) test at alpha = 1, beta = 0: the residuals' gradient in
      // (alpha, beta), g = (sum T r, sum r) (the translation's is zero at convergence), against
      // its covariance sigma^2 S, S the photometric information marginalized over the translation
      // (the Schur complement of the translation block).
      int need = lost;
      if (!lost) {
        const float det = Sxx * Syy - Sxy * Sxy;
        const float i00 = Syy / det, i01 = -Sxy / det, i11 = Sxx / det;
        const float s00 = STT + 1e-4f * (float)n - (SxT * (i00 * SxT + i01 * SyT) + SyT * (i01 * SxT + i11 * SyT));
        const float s01 = ST - (SxT * (i00 * Sx + i01 * Sy) + SyT * (i01 * Sx + i11 * Sy));
        const float s11 = (float)n * (1.f + 1e-4f) - (Sx * (i00 * Sx + i01 * Sy) + Sy * (i01 * Sx + i11 * Sy));
        const float det_s = s00 * s11 - s01 * s01;
        const float sigma2 = sum_rr / (float)max(n - 2, 1);
        if (det > 0.f && det_s > 0.f && sigma2 > 0.f) {
          // the one-step estimate of the change, S^-1 g, and the statistic g' S^-1 g / sigma^2
          const float da = (s11 * sum_tr - s01 * sum_r) / det_s, db = (s00 * sum_r - s01 * sum_tr) / det_s;
          const float score = (sum_tr * da + sum_r * db) / sigma2;
          need = score > 9.21f && (fabs(da) >= 0.05f || fabs(db) >= 5.f / 255.f); // chi2(2) at 1%
        }
      }
      if (!need)
        break;
      ql = q_coarse; // all four from the coarser estimate, not from where classic KLT drifted
      alpha = alpha_coarse;
      beta = beta_coarse;
      photo_dof = 2;
      pass = 1;
      it = 0;
      lost = 0;
      prev_step = (float2)(0.f, 0.f);
    }
    if (lost)
      return 0;
    q = ql / scale; // back to level 0
    if (at_bottom)
      *residual = e_mean;
  }
  *q_io = q;
  return 1;
}

/// Tracks every point of `prev` (A) into B; `next` holds the guesses on entry and the tracked
/// positions on exit. With max_fb > 0 each track is followed back into A from where it landed,
/// starting at its origin, and must return within max_fb pixels.
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void lk_track(LEVELS8(A), LEVELS8(B), const int levels, __global const float2 *prev, __global float2 *next, __global uchar *status,
              __global float *error, const int finest, const int half_win, const int iterations, const float epsilon,
              const float min_eigen, const int photometric, const float max_fb) {
  __local float P[(MAX_WIN + 2) * (MAX_WIN + 2)]; // the template with a one-pixel border
  __local float red[9 * WG];
  const int idx = get_group_id(0), lid = get_local_id(0);
  const float2 p0 = prev[idx];
  float2 q = next[idx];
  float residual = 0.f;
  int ok = lk_pyramid(PASS8(A), PASS8(B), levels, finest, p0, &q, P, red, half_win, iterations, epsilon, min_eigen, photometric,
                      &residual);
  if (ok && max_fb > 0.f) {
    float2 back = p0; // back from where it landed, starting at its origin
    float back_residual = 0.f;
    ok = lk_pyramid(PASS8(B), PASS8(A), levels, finest, q, &back, P, red, half_win, iterations, epsilon, min_eigen, photometric,
                    &back_residual);
    const float2 dv = back - p0;
    ok = ok && dot(dv, dv) <= max_fb * max_fb;
  }
  if (lid == 0) {
    status[idx] = (uchar)ok;
    next[idx] = q;
    error[idx] = residual * 255.f; // mean |residual| in gray levels
  }
}
)CLC";

} // namespace libretrackcl

#endif // LIBRETRACKCL_KERNELS_H
