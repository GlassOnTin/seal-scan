#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

namespace {

struct GaussConvolve {
    float sigma = 2.0f;
    std::vector<float> mask0;
    int r0 = 0;
    std::vector<float> mask1;
    int r1 = 0;
    std::vector<float> mask2;
    int r2 = 0;

    explicit GaussConvolve(float s) : sigma(s) {
        constexpr double MAX_0 = 3.09023230616781;
        constexpr double MAX_1 = 3.46087178201605;
        constexpr double MAX_2 = 3.82922419517181;
        constexpr double INV_SQRT_2PI = 0.3989422804014327;
        constexpr double SQRT_2 = 1.4142135623730951;

        r0 = static_cast<int>(std::ceil(static_cast<double>(s) * MAX_0));
        mask0.resize(2 * r0 + 1);
        for (int i = 1 - r0; i <= r0 - 1; ++i) {
            double d1 = std::erfc(-((0.5f - static_cast<float>(i)) / s) / SQRT_2);
            double d2 = std::erfc(-((static_cast<float>(-i) - 0.5f) / s) / SQRT_2);
            mask0[r0 + i] = static_cast<float>(d1 * 0.5) - static_cast<float>(d2 * 0.5);
        }
        {
            double d1 = std::erfc(-((static_cast<float>(r0) - 0.5f) / s) / SQRT_2);
            mask0[0] = 1.0f - static_cast<float>(d1 * 0.5);
            double d2 = std::erfc(-((0.5f - static_cast<float>(r0)) / s) / SQRT_2);
            mask0[2 * r0] = static_cast<float>(d2 * 0.5);
        }

        r1 = static_cast<int>(std::ceil(static_cast<double>(s) * MAX_1));
        mask1.resize(2 * r1 + 1);
        double c1 = INV_SQRT_2PI / static_cast<double>(s);
        for (int i = 1 - r1; i <= r1 - 1; ++i) {
            float x1 = (0.5f - static_cast<float>(i)) / s;
            float x2 = (static_cast<float>(-i) - 0.5f) / s;
            float e1 = std::exp(-0.5f * x1 * x1);
            float e2 = std::exp(-0.5f * x2 * x2);
            mask1[r1 + i] = static_cast<float>(e1 * c1) - static_cast<float>(e2 * c1);
        }
        {
            float x1 = (static_cast<float>(r1) - 0.5f) / s;
            mask1[0] = -static_cast<float>(std::exp(-0.5f * x1 * x1) * c1);
            float x2 = (0.5f - static_cast<float>(r1)) / s;
            mask1[2 * r1] = static_cast<float>(std::exp(-0.5f * x2 * x2) * c1);
        }

        r2 = static_cast<int>(std::ceil(static_cast<double>(s) * MAX_2));
        mask2.resize(2 * r2 + 1);
        float s3 = std::pow(s, 3.0f);
        for (int i = 1 - r2; i <= r2 - 1; ++i) {
            float fi = static_cast<float>(i);
            float fni = static_cast<float>(-i);
            double u1 = static_cast<double>((0.5f - fi) / s);
            double u2 = static_cast<double>((fni - 0.5f) / s);
            double e1 = std::exp(-0.5 * u1 * u1);
            double e2 = std::exp(-0.5 * u2 * u2);
            float v1 = static_cast<float>(e1 * ((-static_cast<double>(0.5f - fi) * INV_SQRT_2PI) / s3));
            float v2 = static_cast<float>(e2 * ((-static_cast<double>(fni - 0.5f) * INV_SQRT_2PI) / s3));
            mask2[r2 + i] = v1 - v2;
        }
        {
            float x1 = static_cast<float>(r2) - 0.5f;
            double u1 = static_cast<double>(x1 / s);
            double e1 = std::exp(-0.5 * u1 * u1);
            mask2[0] = -static_cast<float>(e1 * ((-static_cast<double>(x1) * INV_SQRT_2PI) / s3));
            float x2 = 0.5f - static_cast<float>(r2);
            double u2 = static_cast<double>(x2 / s);
            double e2 = std::exp(-0.5 * u2 * u2);
            mask2[2 * r2] = static_cast<float>(e2 * ((-static_cast<double>(x2) * INV_SQRT_2PI) / s3));
        }
    }

    // Smooth along Y (rows), clamped borders matching Steger convolve_rows_gauss
    static void convolve_y(const uint8_t* src, const float* h_center, int rad, float* dst, int w, int h) {
        for (int y = 0; y < h; ++y) {
            float* out_row = dst + y * w;
            std::memset(out_row, 0, sizeof(float) * w);
            for (int k = -rad; k <= rad; ++k) {
                int yy = y + k;
                if (yy < 0) yy = 0;
                else if (yy >= h) yy = h - 1;
                const uint8_t* in_row = src + yy * w;
                float weight = h_center[k];
                for (int x = 0; x < w; ++x) {
                    out_row[x] += static_cast<float>(in_row[x]) * weight;
                }
            }
        }
    }

    // Cross-correlate along X (cols), clamped borders matching Steger convolve_cols_gauss
    static void convolve_x(const float* src, const float* h_center, int rad, float* dst, int w, int h) {
        for (int y = 0; y < h; ++y) {
            const float* in_row = src + y * w;
            float* out_row = dst + y * w;
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -rad; k <= rad; ++k) {
                    int xx = x + k;
                    if (xx < 0) xx = 0;
                    else if (xx >= w) xx = w - 1;
                    acc += in_row[xx] * h_center[k];
                }
                out_row[x] = acc;
            }
        }
    }

    void convolve_c_cc_fast(const uint8_t* img, float* rc, float* rcc, int w, int h, float* tmp) const {
        convolve_y(img, mask0.data() + r0, r0, tmp, w, h);
        convolve_x(tmp, mask1.data() + r1, r1, rc, w, h);
        convolve_x(tmp, mask2.data() + r2, r2, rcc, w, h);
    }

    float calc_rc_point(const uint8_t* img, int px, int py, int w) const {
        const float* h1 = mask1.data() + r1;
        float sum_y = 0.0f;
        for (int ky = -r1; ky <= r1; ++ky) {
            const uint8_t* row = img + (py + ky) * w;
            float sum_x = 0.0f;
            for (int kx = -r1; kx <= r1; ++kx) {
                sum_x += static_cast<float>(row[px + kx]) * h1[kx];
            }
            sum_y += sum_x * h1[ky];
        }
        return sum_y;
    }

    float calc_rr_point(const uint8_t* img, int px, int py, int w) const {
        const float* h0 = mask0.data() + r0;
        const float* h2 = mask2.data() + r2;
        float sum_y = 0.0f;
        for (int ky = -r2; ky <= r2; ++ky) {
            const uint8_t* row = img + (py + ky) * w;
            float sum_x = 0.0f;
            for (int kx = -r0; kx <= r0; ++kx) {
                sum_x += static_cast<float>(row[px + kx]) * h0[kx];
            }
            sum_y += sum_x * h2[ky];
        }
        return sum_y;
    }
};

struct DotNode {
    int32_t x;
    int32_t y;
    int32_t up_dot;
    int32_t down_dot;
    int32_t chain_id;
    int16_t line_id;
    int16_t decoded_col;
    uint8_t bit;
    uint8_t has_right;
    uint16_t pad;
};

} // namespace

extern "C" {

int seal_triangulate_grid(
    const float* xyz,
    const int32_t* grid_vid,       // [num_rows * num_cols], -1 if empty else vertex index
    int num_rows,
    int num_cols,
    float max_edge_over_z,
    float max_aspect,
    int32_t* out_faces,            // [max_faces * 3]
    int max_faces
) {
    if (!xyz || !grid_vid || !out_faces || max_faces <= 0) return 0;
    int n_faces = 0;
    auto try_add_tri = [&](int v0, int v1, int v2) {
        if (v0 < 0 || v1 < 0 || v2 < 0 || n_faces >= max_faces) return;
        const float* p0 = xyz + v0 * 3;
        const float* p1 = xyz + v1 * 3;
        const float* p2 = xyz + v2 * 3;
        double e01 = std::hypot(std::hypot(p0[0] - p1[0], p0[1] - p1[1]), p0[2] - p1[2]);
        double e02 = std::hypot(std::hypot(p0[0] - p2[0], p0[1] - p2[1]), p0[2] - p2[2]);
        double e12 = std::hypot(std::hypot(p1[0] - p2[0], p1[1] - p2[1]), p1[2] - p2[2]);
        double e_max = std::max({e01, e02, e12});
        double e_min = std::min({e01, e02, e12});
        double z_lo = std::min({static_cast<double>(p0[2]), static_cast<double>(p1[2]), static_cast<double>(p2[2])});
        if (e_min <= 1e-9 || z_lo <= 1e-6) return;
        if ((e_max / z_lo < static_cast<double>(max_edge_over_z)) &&
            (e_max / e_min < static_cast<double>(max_aspect))) {
            out_faces[n_faces * 3 + 0] = v0;
            out_faces[n_faces * 3 + 1] = v1;
            out_faces[n_faces * 3 + 2] = v2;
            ++n_faces;
        }
    };
    for (int r = 1; r < num_rows - 1; ++r) {
        for (int c = 0; c < num_cols - 1; ++c) {
            int v_tl = grid_vid[r * num_cols + c];
            int v_tr = grid_vid[r * num_cols + c + 1];
            int v_bl = grid_vid[(r + 1) * num_cols + c];
            int v_br = grid_vid[(r + 1) * num_cols + c + 1];
            if (v_tl >= 0 && v_bl >= 0 && v_tr >= 0) {
                try_add_tri(v_tl, v_tr, v_bl);
            }
            if (v_tr >= 0 && v_bl >= 0 && v_br >= 0) {
                try_add_tri(v_tr, v_br, v_bl);
            }
        }
    }
    return n_faces;
}

int seal_oneshot_decode_v2(
    const uint8_t* rect_img,       // [height * width] stereo-rectified Camera A image
    int width,
    int height,
    int num_rows,                  // 162
    int num_cols,                  // 140
    int row_phase_offset,          // 5
    int num_lines,                 // 154
    const int32_t* line_ids,       // [num_lines]
    const float* line_slopes,      // [num_lines]
    const float* line_intercepts,  // [num_lines]
    const uint8_t* code_mat,       // [6 * num_cols] sliced binary pattern {0, 1}
    const double* proj_col_x_lut,  // [num_cols * height] polynomial rectified projector X
    const double* Q_mat,           // [16] 4x4 stereoRectify Q matrix
    const double* R1_inv,          // [9] 3x3 inverse of R1
    float sigma,                   // 2.0f
    float rcc_thresh,              // -0.05f
    int smooth_bonus,              // 5 or 10
    float z_min,                   // e.g. 100.0f
    float z_max,                   // e.g. 350.0f
    int min_comp_size,             // minimum connected grid component size (default 300)
    float max_edge_over_z,         // maximum triangle edge / min_z ratio (default 0.018)
    float max_aspect,              // maximum triangle edge aspect ratio (default 10.0)
    float* out_xyz,                // [max_pts * 3] output points in Camera A frame (mm)
    int32_t* out_rc,               // [max_pts * 2] (line_id, decoded_col)
    float* out_snr,                // [max_pts] optional positive ridge strength -I_xx (or nullptr)
    int32_t* out_rect_xy,          // [max_pts * 2] optional rectified (px, py) (or nullptr)
    uint8_t* out_bit_match,        // [max_pts] optional 1 if dot bit == code_mat[phase, col] (or nullptr)
    float* out_prominence,         // [max_pts] optional horizontal ridge prominence DN (or nullptr)
    int max_pts,
    int32_t* out_faces,            // [max_faces * 3] optional triangle vertex indices (or nullptr)
    int max_faces,
    int32_t* out_stats             // [5]: [num_dots, num_chains, largest_comp, num_3d_pts, num_faces]
) {
    const int margin = 20;
    GaussConvolve gc(sigma);

    // Build lookup_table[6][8] of candidate column c in [0 .. num_cols - 3]
    std::vector<int> lookup[6][8];
    for (int c = 0; c < num_cols - 2; ++c) {
        for (int p = 0; p < 6; ++p) {
            uint8_t b0 = code_mat[p * num_cols + c];
            uint8_t b1 = code_mat[p * num_cols + c + 1];
            uint8_t b2 = code_mat[p * num_cols + c + 2];
            int code3 = (b2 * 2 + b1) * 2 + b0;
            lookup[p][code3].push_back(c);
        }
    }
    std::vector<int> phase_of_row(num_rows, 0);
    for (int r = 0; r < num_rows; ++r) {
        phase_of_row[r] = ((r - row_phase_offset) % 6 + 6) % 6;
    }

    // 1. Steger horizontal ridge extraction
    const size_t npix = static_cast<size_t>(width) * height;
    std::vector<float> rc(npix, 0.0f);
    std::vector<float> rcc(npix, 0.0f);
    std::vector<float> tmp(npix, 0.0f);
    gc.convolve_c_cc_fast(rect_img, rc.data(), rcc.data(), width, height, tmp.data());

    std::vector<int32_t> label_map(npix, -1);
    std::vector<float> subpix_dx(npix, NAN);
    for (int y = margin; y < height - margin; ++y) {
        for (int x = margin; x < width - margin; ++x) {
            size_t idx = static_cast<size_t>(y) * width + x;
            float v_rcc = rcc[idx];
            if (v_rcc <= rcc_thresh) {
                float dx = -rc[idx] / v_rcc;
                if (std::fabs(dx) < 1.5f) {
                    label_map[idx] = -2;
                    subpix_dx[idx] = dx;
                }
            }
        }
    }

    // 2. Sample along the 154 horizontal scanlines and pick minimum |dx| per ridge crossing
    std::vector<DotNode> dots;
    dots.reserve(num_rows * num_cols);
    std::vector<std::vector<std::pair<int, int>>> line_pts(num_lines);
    for (int li = 0; li < num_lines; ++li) {
        float slope = line_slopes[li];
        float intercept = line_intercepts[li];
        int16_t lid = static_cast<int16_t>(line_ids[li]);
        float best_abs = NAN;
        int best_x = -1, best_y = -1;

        for (int x = margin; x < width - margin; ++x) {
            int y = static_cast<int>(std::round(static_cast<float>(x) * slope + intercept));
            if (y <= margin || y >= height - margin) continue;
            line_pts[li].push_back({x, y});
            size_t idx = static_cast<size_t>(y) * width + x;
            float dx = subpix_dx[idx];
            if (std::isnan(dx)) {
                if (!std::isnan(best_abs)) {
                    DotNode dn{};
                    dn.x = best_x;
                    dn.y = best_y;
                    dn.up_dot = -1;
                    dn.down_dot = -1;
                    dn.chain_id = -1;
                    dn.line_id = lid;
                    dn.decoded_col = -1;
                    dots.push_back(dn);
                    best_abs = NAN;
                }
            } else {
                float adx = std::fabs(dx);
                label_map[idx] = static_cast<int32_t>(dots.size());
                if (std::isnan(best_abs) || adx < best_abs) {
                    best_abs = adx;
                    best_x = x;
                    best_y = y;
                }
            }
        }
        if (!std::isnan(best_abs)) {
            DotNode dn{};
            dn.x = best_x;
            dn.y = best_y;
            dn.up_dot = -1;
            dn.down_dot = -1;
            dn.chain_id = -1;
            dn.line_id = lid;
            dn.decoded_col = -1;
            dots.push_back(dn);
        }
    }

    const int ndots = static_cast<int>(dots.size());
    if (out_stats) {
        out_stats[0] = ndots;
        out_stats[1] = 0;
        out_stats[2] = 0;
        out_stats[3] = 0;
        out_stats[4] = 0;
    }
    if (ndots < 10) return 0;

    // 3. Downward ridge flood-fill linking dots on line_id -> line_id + 1
    std::vector<size_t> stack_q;
    stack_q.reserve(4096);
    for (int li = 0; li < num_lines; ++li) {
        for (const auto& pt : line_pts[li]) {
            size_t idx0 = static_cast<size_t>(pt.second) * width + pt.first;
            int32_t d_id = label_map[idx0];
            if (d_id >= 0 && dots[d_id].down_dot == -1) {
                stack_q.clear();
                stack_q.push_back(idx0 - 1);
                stack_q.push_back(idx0 + 1);
                stack_q.push_back(idx0 + width - 1);
                stack_q.push_back(idx0 + width + 1);
                stack_q.push_back(idx0 + width);
                while (!stack_q.empty() && dots[d_id].down_dot == -1) {
                    size_t cur = stack_q.back();
                    stack_q.pop_back();
                    int32_t v = label_map[cur];
                    if (v == -2) {
                        label_map[cur] = d_id;
                        v = d_id;
                        stack_q.push_back(cur - 1);
                        stack_q.push_back(cur + 1);
                        stack_q.push_back(cur + width - 1);
                        stack_q.push_back(cur + width + 1);
                        stack_q.push_back(cur + width);
                    }
                    if (v >= 0 && v != d_id && dots[v].line_id == dots[d_id].line_id + 1) {
                        dots[d_id].down_dot = v;
                    }
                }
            }
        }
    }

    // 4. Horizontal neighbor check (< 20 px) & extract vertical chains
    std::vector<std::vector<int>> chains;
    for (int i = 0; i < ndots - 1; ++i) {
        dots[i].has_right = (dots[i].line_id == dots[i + 1].line_id && dots[i + 1].x < dots[i].x + 20) ? 1 : 0;
        if (dots[i].chain_id == -1 && dots[i].down_dot != -1) {
            std::vector<int> ch;
            ch.push_back(i);
            int cur = dots[i].down_dot;
            while (cur != -1 && dots[cur].chain_id == -1) {
                ch.push_back(cur);
                dots[cur].chain_id = static_cast<int>(chains.size());
                cur = dots[cur].down_dot;
            }
            if (ch.size() > 1) {
                dots[i].chain_id = static_cast<int>(chains.size());
                chains.push_back(std::move(ch));
            }
        }
    }
    dots[ndots - 1].has_right = 0;
    if (out_stats) out_stats[1] = static_cast<int32_t>(chains.size());

    // 5. Compute Koenderink Hessian Shape Index bit {0, 1} for every dot
    constexpr double PI = 3.141592653589793;
    constexpr double TWO_PI = 6.283185307179586;
    for (int i = 0; i < ndots; ++i) {
        int px = dots[i].x;
        int py = dots[i].y;
        float e_xx = rcc[static_cast<size_t>(py) * width + px];
        float e_xy = gc.calc_rc_point(rect_img, px, py, width);
        float e_yy = gc.calc_rr_point(rect_img, px, py, width);
        float l1 = e_yy;
        float l2 = e_xx;
        if (e_xy != 0.0f) {
            float tau = ((e_xx - e_yy) * 0.5f) / e_xy;
            float t = 1.0f / (std::fabs(tau) + std::sqrt(tau * tau + 1.0f));
            if (tau < 0.0f) t = -t;
            l1 = e_yy - e_xy * t;
            l2 = e_xx + e_xy * t;
        }
        float l_small = l2, l_large = l1;
        if (std::fabs(l1) < std::fabs(l2) || (std::fabs(l1) == std::fabs(l2) && l1 >= l2)) {
            l_small = l1;
            l_large = l2;
        }
        float ang = std::atan2(l_small, l_large);
        double shape_idx = ((static_cast<double>(ang) + PI) * 255.0) / TWO_PI;
        dots[i].bit = (shape_idx >= 50.0) ? 1 : 0;
    }

    // 6. 2-Stage Dynamic Programming Decoding
    std::vector<std::vector<int>> score(ndots, std::vector<int>(num_cols, 0));
    for (int i = 0; i < ndots - 2; ++i) {
        if (dots[i].has_right && dots[i + 1].has_right) {
            int lid = dots[i].line_id;
            if (lid >= 0 && lid < num_rows) {
                int p = phase_of_row[lid];
                int code3 = (dots[i + 2].bit * 2 + dots[i + 1].bit) * 2 + dots[i].bit;
                for (int c : lookup[p][code3]) {
                    score[i][c] += 1;
                    score[i + 1][c + 1] += 1;
                    score[i + 2][c + 2] += 1;
                }
            }
        }
    }

    // Stage 6a: Vertical DP along each vertical stripe chain
    std::vector<int> dp_cur(num_cols), dp_prev(num_cols);
    std::vector<int> backptr(ndots * num_cols, 0);
    for (const auto& ch : chains) {
        int L = static_cast<int>(ch.size());
        dp_cur = score[ch[0]];
        for (int t = 1; t < L; ++t) {
            dp_prev = dp_cur;
            int best_prev = 0;
            for (int c = 1; c < num_cols; ++c) {
                if (dp_prev[c] > dp_prev[best_prev]) best_prev = c;
            }
            for (int c = 0; c < num_cols; ++c) {
                int stay_val = dp_prev[c] + smooth_bonus;
                int chosen_val;
                if (dp_prev[best_prev] < stay_val) {
                    backptr[t * num_cols + c] = c;
                    chosen_val = stay_val;
                } else {
                    backptr[t * num_cols + c] = best_prev;
                    chosen_val = dp_prev[best_prev];
                }
                dp_cur[c] = chosen_val + score[ch[t]][c];
            }
        }
        int best_c = 0;
        for (int c = 1; c < num_cols; ++c) {
            if (dp_cur[c] > dp_cur[best_c]) best_c = c;
        }
        for (int t = L - 1; t >= 1; --t) {
            score[ch[t]][best_c] += smooth_bonus;
            best_c = backptr[t * num_cols + best_c];
        }
        score[ch[0]][best_c] += smooth_bonus;
    }

    // Stage 6b: Horizontal DP along each horizontal scanline run
    int run_len = 1;
    dp_cur = score[0];
    for (int i = 1; i < ndots; ++i) {
        if (dots[i - 1].has_right) {
            dp_prev = dp_cur;
            int best_prev = 0;
            for (int c = 1; c < num_cols; ++c) {
                if (dp_prev[c] > dp_prev[best_prev]) best_prev = c;
            }
            dp_cur[0] = dp_prev[0] + score[i][0];
            backptr[run_len * num_cols + 0] = 0;
            for (int c = 1; c < num_cols; ++c) {
                int step_val = dp_prev[c - 1] + 1;
                if (dp_prev[best_prev] < step_val) {
                    backptr[run_len * num_cols + c] = c - 1;
                    dp_cur[c] = step_val + score[i][c];
                } else {
                    backptr[run_len * num_cols + c] = best_prev;
                    dp_cur[c] = dp_prev[best_prev] + score[i][c];
                }
            }
            ++run_len;
        } else {
            int best_c = 0;
            for (int c = 1; c < num_cols; ++c) {
                if (dp_cur[c] > dp_cur[best_c]) best_c = c;
            }
            dots[i - 1].decoded_col = static_cast<int16_t>(best_c);
            for (int t = run_len - 1; t >= 1; --t) {
                best_c = backptr[t * num_cols + best_c];
                dots[i - 1 - (run_len - t)].decoded_col = static_cast<int16_t>(best_c);
            }
            run_len = 1;
            dp_cur = score[i];
        }
    }
    {
        int best_c = 0;
        for (int c = 1; c < num_cols; ++c) {
            if (dp_cur[c] > dp_cur[best_c]) best_c = c;
        }
        dots[ndots - 1].decoded_col = static_cast<int16_t>(best_c);
        for (int t = run_len - 1; t >= 1; --t) {
            best_c = backptr[t * num_cols + best_c];
            dots[ndots - 1 - (run_len - t)].decoded_col = static_cast<int16_t>(best_c);
        }
    }

    // 7. Connected component pruning & grid assignment
    dots[0].has_right = 0;
    dots[0].up_dot = -1;
    dots[0].down_dot = -1;
    for (int i = 1; i < ndots - 1; ++i) {
        if (dots[i].decoded_col == -1) {
            dots[i].has_right = 0;
            dots[i].up_dot = -1;
            dots[i].down_dot = -1;
        } else {
            dots[i].has_right = (dots[i].has_right && (dots[i].decoded_col + 1 == dots[i + 1].decoded_col)) ? 1 : 0;
            if (dots[i].down_dot != -1) {
                int dd = dots[i].down_dot;
                if (dots[i].decoded_col == dots[dd].decoded_col) {
                    dots[dd].up_dot = i;
                } else {
                    dots[i].down_dot = -1;
                }
            }
        }
        dots[i].chain_id = -1;
    }
    dots[ndots - 1].has_right = 0;
    dots[ndots - 1].up_dot = -1;
    dots[ndots - 1].down_dot = -1;
    dots[ndots - 1].chain_id = -1;

    std::vector<int> comp_sizes(1, -1);
    std::vector<int> dfs;
    int comp_id = 1;
    int largest_comp = 0;
    for (int i = 1; i < ndots - 1; ++i) {
        if (dots[i].chain_id == -1) {
            dfs.clear();
            dfs.push_back(i);
            int sz = 0;
            while (!dfs.empty()) {
                int u = dfs.back();
                dfs.pop_back();
                if (u <= 0 || u >= ndots - 1) continue;
                if (dots[u].chain_id == -1) {
                    dots[u].chain_id = comp_id;
                    ++sz;
                    if (dots[u].has_right) dfs.push_back(u + 1);
                    if (dots[u - 1].has_right) dfs.push_back(u - 1);
                    if (dots[u].up_dot != -1) dfs.push_back(dots[u].up_dot);
                    if (dots[u].down_dot != -1) dfs.push_back(dots[u].down_dot);
                }
            }
            comp_sizes.push_back(sz);
            if (sz > largest_comp) largest_comp = sz;
            ++comp_id;
        }
    }
    if (out_stats) out_stats[2] = largest_comp;

    std::vector<int> grid(num_rows * num_cols, -1);
    for (int i = 1; i < ndots - 1; ++i) {
        int cid = dots[i].chain_id;
        int r = dots[i].line_id;
        int c = dots[i].decoded_col;
        if (c >= 0 && c < num_cols && r >= 0 && r < num_rows && cid > 0 && comp_sizes[cid] > min_comp_size) {
            int prev = grid[r * num_cols + c];
            if (prev != -1) {
                int prev_sz = comp_sizes[dots[prev].chain_id];
                int cur_sz = comp_sizes[cid];
                int prev_deg = (dots[prev].up_dot != -1) + (dots[prev].down_dot != -1);
                int cur_deg = (dots[i].up_dot != -1) + (dots[i].down_dot != -1);
                if (cur_sz < prev_sz || (cur_sz == prev_sz && cur_deg <= prev_deg)) {
                    continue;
                }
            }
            grid[r * num_cols + c] = i;
        }
    }

    // 8. Stereo Disparity -> 3D Point Triangulation in Camera A Coordinates
    const double q03 = Q_mat[3];
    const double q13 = Q_mat[7];
    const double q23 = Q_mat[11];
    const double q32 = Q_mat[14];
    const double q33 = Q_mat[15];
    double d1 = (q23 / static_cast<double>(z_min) - q33) / q32;
    double d2 = (q23 / static_cast<double>(z_max) - q33) / q32;
    double disp_min = std::min(d1, d2);
    double disp_max = std::max(d1, d2);

    std::vector<int> grid_vid(num_rows * num_cols, -1);
    int n_out = 0;
    for (int r = 0; r < num_rows; ++r) {
        for (int c = 0; c < num_cols; ++c) {
            int di = grid[r * num_cols + c];
            if (di == -1) continue;
            int px = dots[di].x;
            int py = dots[di].y;
            double x_cam = static_cast<double>(px) + static_cast<double>(subpix_dx[static_cast<size_t>(py) * width + px]);
            double x_proj = proj_col_x_lut[c * height + py];
            double disp = x_cam - x_proj;
            if (disp < disp_min || disp > disp_max) continue;

            double inv_w = 1.0 / (disp * q32 + q33);
            double xr = (x_cam + q03) * inv_w;
            double yr = (static_cast<double>(py) + q13) * inv_w;
            double zr = q23 * inv_w;

            double X = R1_inv[0] * xr + R1_inv[1] * yr + R1_inv[2] * zr;
            double Y = R1_inv[3] * xr + R1_inv[4] * yr + R1_inv[5] * zr;
            double Z = R1_inv[6] * xr + R1_inv[7] * yr + R1_inv[8] * zr;

            if (n_out < max_pts) {
                out_xyz[n_out * 3 + 0] = static_cast<float>(X);
                out_xyz[n_out * 3 + 1] = static_cast<float>(Y);
                out_xyz[n_out * 3 + 2] = static_cast<float>(Z);
                if (out_rc) {
                    out_rc[n_out * 2 + 0] = r;
                    out_rc[n_out * 2 + 1] = c;
                }
                if (out_snr) {
                    out_snr[n_out] = -rcc[static_cast<size_t>(py) * width + px];
                }
                if (out_rect_xy) {
                    out_rect_xy[n_out * 2 + 0] = px;
                    out_rect_xy[n_out * 2 + 1] = py;
                }
                if (out_bit_match) {
                    int ph = phase_of_row[r];
                    uint8_t expected = code_mat[ph * num_cols + c];
                    out_bit_match[n_out] = (dots[di].bit == expected) ? 1 : 0;
                }
                if (out_prominence) {
                    const uint8_t* row_ptr = rect_img + static_cast<size_t>(py) * width;
                    int x_lo = std::max(0, px - 7);
                    int x_hi = std::min(width - 1, px + 7);
                    int c_lo = std::max(0, px - 1);
                    int c_hi = std::min(width - 1, px + 1);
                    uint8_t v_min = 255;
                    uint8_t v_max = 0;
                    for (int xx = x_lo; xx <= x_hi; ++xx) {
                        if (row_ptr[xx] < v_min) v_min = row_ptr[xx];
                    }
                    for (int xx = c_lo; xx <= c_hi; ++xx) {
                        if (row_ptr[xx] > v_max) v_max = row_ptr[xx];
                    }
                    out_prominence[n_out] = static_cast<float>(static_cast<int>(v_max) - static_cast<int>(v_min));
                }
                grid_vid[r * num_cols + c] = n_out;
                ++n_out;
            }
        }
    }

    int n_faces = 0;
    if (out_faces && max_faces > 0 && n_out >= 3) {
        n_faces = seal_triangulate_grid(
            out_xyz, grid_vid.data(), num_rows, num_cols,
            max_edge_over_z, max_aspect, out_faces, max_faces
        );
    }

    if (out_stats) {
        out_stats[3] = n_out;
        out_stats[4] = n_faces;
    }
    return n_out;
}

int seal_oneshot_decode_ex(
    const uint8_t* rect_img,
    int width,
    int height,
    int num_rows,
    int num_cols,
    int row_phase_offset,
    int num_lines,
    const int32_t* line_ids,
    const float* line_slopes,
    const float* line_intercepts,
    const uint8_t* code_mat,
    const double* proj_col_x_lut,
    const double* Q_mat,
    const double* R1_inv,
    float sigma,
    float rcc_thresh,
    int smooth_bonus,
    float z_min,
    float z_max,
    int min_comp_size,
    float max_edge_over_z,
    float max_aspect,
    float* out_xyz,
    int32_t* out_rc,
    float* out_snr,
    int32_t* out_rect_xy,
    int max_pts,
    int32_t* out_faces,
    int max_faces,
    int32_t* out_stats
) {
    return seal_oneshot_decode_v2(
        rect_img, width, height, num_rows, num_cols, row_phase_offset,
        num_lines, line_ids, line_slopes, line_intercepts, code_mat,
        proj_col_x_lut, Q_mat, R1_inv, sigma, rcc_thresh, smooth_bonus,
        z_min, z_max, min_comp_size, max_edge_over_z, max_aspect,
        out_xyz, out_rc, out_snr, out_rect_xy, nullptr, nullptr,
        max_pts, out_faces, max_faces, out_stats
    );
}

int seal_oneshot_decode(
    const uint8_t* rect_img,
    int width,
    int height,
    int num_rows,
    int num_cols,
    int row_phase_offset,
    int num_lines,
    const int32_t* line_ids,
    const float* line_slopes,
    const float* line_intercepts,
    const uint8_t* code_mat,
    const double* proj_col_x_lut,
    const double* Q_mat,
    const double* R1_inv,
    float sigma,
    float rcc_thresh,
    int smooth_bonus,
    float z_min,
    float z_max,
    int min_comp_size,
    float max_edge_over_z,
    float max_aspect,
    float* out_xyz,
    int32_t* out_rc,
    int max_pts,
    int32_t* out_faces,
    int max_faces,
    int32_t* out_stats
) {
    return seal_oneshot_decode_ex(
        rect_img, width, height, num_rows, num_cols, row_phase_offset,
        num_lines, line_ids, line_slopes, line_intercepts, code_mat,
        proj_col_x_lut, Q_mat, R1_inv, sigma, rcc_thresh, smooth_bonus,
        z_min, z_max, min_comp_size, max_edge_over_z, max_aspect,
        out_xyz, out_rc, nullptr, nullptr, max_pts, out_faces, max_faces, out_stats
    );
}

} // extern "C"
