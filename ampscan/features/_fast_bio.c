/* High-throughput OpenMP C kernel for AMPscan v3 497-D biophysical features.
 * Bit-for-bit mathematical parity with ampscan/features/biophysical.py.
 * Compile:
 *   gcc -O3 -march=native -fopenmp -shared -fPIC -o _fast_bio.so _fast_bio.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define N_FEATURES 497
#define MAX_SEQ_BUF 128

/* AA20 order: A C D E F G H I K L M N P Q R S T V W Y */
static const double KD_LUT[20] = {
    1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
    1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3
};

static const double EIS_LUT[20] = {
    0.62, 0.29, -0.90, -0.74, 1.19, 0.48, -0.40, 1.38, -1.50, 1.06,
    0.64, -0.78, 0.12, -0.85, -2.53, -0.18, -0.05, 1.08, 0.81, 0.26
};

static const double BOMAN_LUT[20] = {
    -1.81, -1.28, 8.72, 6.81, -2.98, -0.94, 4.66, -4.92, 5.55, -4.92,
    -2.35, 6.64, 0.0, 5.54, 14.92, 3.40, 2.57, -4.04, -2.33, 0.14
};

/* A=0, C=1, D=2, E=3, F=4, G=5, H=6, I=7, K=8, L=9, M=10, N=11, P=12, Q=13, R=14, S=15, T=16, V=17, W=18, Y=19 */
static const int IS_HYDRO[20] = {
    1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1
};
static const int IS_POLAR[20] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0
};
static const int IS_AROM[20] = {
    0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1
};

/* 7 CTD 3-group LUTs indexed by AA20 */
static const int CTD_LUT[7][20] = {
    /* 0: hydrophobicity: g0=RKEDQN, g1=GASTPHY, g2=CLVIMFW */
    {1, 2, 0, 0, 2, 1, 1, 2, 0, 2, 2, 0, 1, 0, 0, 1, 1, 2, 2, 1},
    /* 1: vdw_volume: g0=GASTPDC, g1=NVEQIL, g2=MHKFRYW */
    {0, 0, 0, 1, 2, 0, 2, 1, 2, 1, 2, 1, 0, 1, 2, 0, 0, 1, 2, 2},
    /* 2: polarity: g0=LIFWCMVY, g1=PATGS, g2=HQRKNED */
    {1, 0, 2, 2, 0, 1, 2, 0, 2, 0, 0, 2, 1, 2, 2, 1, 1, 0, 0, 0},
    /* 3: polarizability: g0=GASDT, g1=CPNVEQIL, g2=KMHFRYW */
    {0, 1, 0, 1, 2, 0, 2, 1, 2, 1, 2, 1, 1, 1, 2, 0, 0, 1, 2, 2},
    /* 4: charge_grp: g0=KR, g1=ANCQGHILMFPSTWYV, g2=DE */
    {1, 1, 2, 2, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1},
    /* 5: sec_struct: g0=EALMQKRH, g1=VIYCWFT, g2=GNPSD */
    {0, 1, 2, 0, 1, 2, 0, 1, 0, 0, 0, 2, 2, 0, 0, 2, 1, 1, 1, 1},
    /* 6: solvent_acc: g0=ALFCGIVW, g1=RKQEND, g2=MPSTHY */
    {0, 0, 1, 1, 0, 0, 2, 0, 1, 0, 2, 1, 2, 1, 1, 2, 2, 0, 0, 2}
};

static int8_t CHAR_TO_IDX[256];
static double COS_A[MAX_SEQ_BUF];
static double SIN_A[MAX_SEQ_BUF];
static double COS_B[MAX_SEQ_BUF];
static double SIN_B[MAX_SEQ_BUF];
static double SC_POS_PH7[20];
static double SC_NEG_PH7[20];
static int TABLES_READY = 0;

static void init_tables(void) {
    if (TABLES_READY) return;
    memset(CHAR_TO_IDX, -1, sizeof(CHAR_TO_IDX));
    const char *aa20 = "ACDEFGHIKLMNPQRSTVWY";
    for (int i = 0; i < 20; ++i) {
        unsigned char u = (unsigned char)aa20[i];
        CHAR_TO_IDX[u] = (int8_t)i;
        CHAR_TO_IDX[u + 32] = (int8_t)i; /* lowercase -> same index */
    }
    const double pi = 3.14159265358979323846;
    const double a_rad = 100.0 * pi / 180.0;
    const double b_rad = 160.0 * pi / 180.0;
    for (int i = 0; i < MAX_SEQ_BUF; ++i) {
        COS_A[i] = cos(i * a_rad);
        SIN_A[i] = sin(i * a_rad);
        COS_B[i] = cos(i * b_rad);
        SIN_B[i] = sin(i * b_rad);
    }
    memset(SC_POS_PH7, 0, sizeof(SC_POS_PH7));
    memset(SC_NEG_PH7, 0, sizeof(SC_NEG_PH7));
    SC_POS_PH7[8]  = 1.0 / (1.0 + pow(10.0, 7.0 - 10.54)); /* K */
    SC_POS_PH7[14] = 1.0 / (1.0 + pow(10.0, 7.0 - 12.48)); /* R */
    SC_POS_PH7[6]  = 1.0 / (1.0 + pow(10.0, 7.0 - 6.04));  /* H */
    SC_NEG_PH7[2]  = 1.0 / (1.0 + pow(10.0, 3.90 - 7.0));  /* D */
    SC_NEG_PH7[3]  = 1.0 / (1.0 + pow(10.0, 4.07 - 7.0));  /* E */
    SC_NEG_PH7[1]  = 1.0 / (1.0 + pow(10.0, 8.18 - 7.0));  /* C */
    SC_NEG_PH7[19] = 1.0 / (1.0 + pow(10.0, 10.46 - 7.0)); /* Y */
    TABLES_READY = 1;
}

static inline double calc_net_charge(const int counts[20], double ph, int disulfide_paired) {
    double pos = 1.0 / (1.0 + pow(10.0, ph - 9.69));
    double neg = 1.0 / (1.0 + pow(10.0, 2.34 - ph));
    int cys = counts[1];
    int free_cys = (disulfide_paired && cys >= 2) ? (cys & 1) : cys;
    if (counts[8])  pos += counts[8]  / (1.0 + pow(10.0, ph - 10.54));
    if (counts[14]) pos += counts[14] / (1.0 + pow(10.0, ph - 12.48));
    if (counts[6])  pos += counts[6]  / (1.0 + pow(10.0, ph - 6.04));
    if (counts[2])  neg += counts[2]  / (1.0 + pow(10.0, 3.90 - ph));
    if (counts[3])  neg += counts[3]  / (1.0 + pow(10.0, 4.07 - ph));
    if (free_cys)   neg += free_cys   / (1.0 + pow(10.0, 8.18 - ph));
    if (counts[19]) neg += counts[19] / (1.0 + pow(10.0, 10.46 - ph));
    return pos - neg;
}

static inline void region_profile(const int8_t *seq, int start, int len, float *out3) {
    if (len <= 0) {
        out3[0] = 0.0f; out3[1] = 0.0f; out3[2] = 0.0f;
        return;
    }
    double q = 0.0, kd = 0.0;
    int hyd = 0;
    for (int i = 0; i < len; ++i) {
        int idx = seq[start + i];
        q += SC_POS_PH7[idx] - SC_NEG_PH7[idx];
        kd += KD_LUT[idx];
        hyd += IS_HYDRO[idx];
    }
    double inv = 1.0 / (double)len;
    out3[0] = (float)(q * inv);
    out3[1] = (float)(kd * inv);
    out3[2] = (float)((double)hyd * inv);
}

static void featurize_single(const uint8_t *raw, int raw_len, float *out) {
    memset(out, 0, sizeof(float) * N_FEATURES);
    int8_t seq[MAX_SEQ_BUF];
    int L = 0;
    for (int i = 0; i < raw_len && L < MAX_SEQ_BUF; ++i) {
        int8_t k = CHAR_TO_IDX[raw[i]];
        if (k >= 0) seq[L++] = k;
    }
    if (L == 0) return;

    int counts[20];
    memset(counts, 0, sizeof(counts));
    for (int i = 0; i < L; ++i) counts[seq[i]]++;

    double invL = 1.0 / (double)L;
    /* 1. AAC (20) */
    for (int i = 0; i < 20; ++i) out[i] = (float)(counts[i] * invL);

    /* 2. DPC (400) */
    if (L >= 2) {
        double invL1 = 1.0 / (double)(L - 1);
        for (int i = 0; i < L - 1; ++i) {
            out[20 + seq[i] * 20 + seq[i + 1]] += (float)invL1;
        }
    }

    /* 3. Sliding-window amphipathicity & GRAVY */
    double cs_ax[MAX_SEQ_BUF + 1], cs_ay[MAX_SEQ_BUF + 1];
    double cs_bx[MAX_SEQ_BUF + 1], cs_by[MAX_SEQ_BUF + 1];
    double cs_kd[MAX_SEQ_BUF + 1];
    cs_ax[0] = cs_ay[0] = cs_bx[0] = cs_by[0] = cs_kd[0] = 0.0;
    double boman_sum = 0.0;
    int hyd_cnt = 0, arom_cnt = 0, polar_cnt = 0;

    for (int i = 0; i < L; ++i) {
        int idx = seq[i];
        double e = EIS_LUT[idx];
        double k = KD_LUT[idx];
        cs_ax[i + 1] = cs_ax[i] + e * COS_A[i];
        cs_ay[i + 1] = cs_ay[i] + e * SIN_A[i];
        cs_bx[i + 1] = cs_bx[i] + e * COS_B[i];
        cs_by[i + 1] = cs_by[i] + e * SIN_B[i];
        cs_kd[i + 1] = cs_kd[i] + k;
        boman_sum += BOMAN_LUT[idx];
        hyd_cnt += IS_HYDRO[idx];
        arom_cnt += IS_AROM[idx];
        polar_cnt += IS_POLAR[idx];
    }

    double muh_a_g = hypot(cs_ax[L], cs_ay[L]) * invL;
    double muh_a_max = muh_a_g, muh_a_mean = muh_a_g;
    if (L > 11) {
        muh_a_max = -1.0;
        double sum_m = 0.0;
        int n_w = L - 10;
        for (int i = 0; i < n_w; ++i) {
            double m = hypot(cs_ax[i + 11] - cs_ax[i], cs_ay[i + 11] - cs_ay[i]) / 11.0;
            if (m > muh_a_max) muh_a_max = m;
            sum_m += m;
        }
        muh_a_mean = sum_m / (double)n_w;
    }

    double muh_b_g = hypot(cs_bx[L], cs_by[L]) * invL;
    double muh_b_max = muh_b_g;
    if (L > 9) {
        muh_b_max = -1.0;
        int n_w = L - 8;
        for (int i = 0; i < n_w; ++i) {
            double m = hypot(cs_bx[i + 9] - cs_bx[i], cs_by[i + 9] - cs_by[i]) / 9.0;
            if (m > muh_b_max) muh_b_max = m;
        }
    }

    double gravy_g = cs_kd[L] * invL;
    double gravy_w9_max = gravy_g, gravy_w9_min = gravy_g;
    if (L > 9) {
        gravy_w9_max = -1e9;
        gravy_w9_min = 1e9;
        int n_w = L - 8;
        for (int i = 0; i < n_w; ++i) {
            double g = (cs_kd[i + 9] - cs_kd[i]) / 9.0;
            if (g > gravy_w9_max) gravy_w9_max = g;
            if (g < gravy_w9_min) gravy_w9_min = g;
        }
    }

    /* 4. Electrostatics & Thermodynamics */
    double q_ph7 = calc_net_charge(counts, 7.0, 0);
    double q_ds  = calc_net_charge(counts, 7.0, 1);
    double lo = 0.0, hi = 14.0;
    for (int it = 0; it < 18; ++it) {
        double mid = 0.5 * (lo + hi);
        if (calc_net_charge(counts, mid, 0) > 0.0) lo = mid;
        else hi = mid;
    }
    double pi_val = 0.5 * (lo + hi);

    int n_k = counts[8], n_r = counts[14], n_d = counts[2], n_e = counts[3], n_h = counts[6];
    double kr_ratio = (n_k + n_r) > 0 ? ((double)n_k / (double)(n_k + n_r)) : 0.5;
    double aliphatic = (100.0 * counts[0] + 290.0 * counts[17] + 390.0 * (counts[7] + counts[9])) * invL / 100.0;

    /* 5. Cysteine & Structural motifs */
    int n_cys = counts[1];
    double has_even_cys_ge4 = (n_cys >= 4 && (n_cys & 1) == 0) ? 1.0 : 0.0;
    int cxc = 0, cxxc = 0, cxxxc = 0;
    for (int i = 0; i < L - 2; ++i) if (seq[i] == 1 && seq[i + 2] == 1) cxc++;
    for (int i = 0; i < L - 3; ++i) if (seq[i] == 1 && seq[i + 3] == 1) cxxc++;
    for (int i = 0; i < L - 4; ++i) if (seq[i] == 1 && seq[i + 4] == 1) cxxxc++;
    double cxc_d   = (double)cxc   / (double)(L > 3 ? (L - 2) : 1);
    double cxxc_d  = (double)cxxc  / (double)(L > 4 ? (L - 3) : 1);
    double cxxxc_d = (double)cxxxc / (double)(L > 5 ? (L - 4) : 1);

    int cur = 420;
    out[cur++] = (float)muh_a_g;
    out[cur++] = (float)muh_a_max;
    out[cur++] = (float)muh_a_mean;
    out[cur++] = (float)muh_b_g;
    out[cur++] = (float)muh_b_max;
    out[cur++] = (float)gravy_w9_max;
    out[cur++] = (float)gravy_w9_min;
    out[cur++] = (float)(q_ph7 * invL);
    out[cur++] = (float)(q_ds * invL);
    out[cur++] = (float)(pi_val / 14.0);
    out[cur++] = (float)((n_k + n_r) * invL);
    out[cur++] = (float)((n_d + n_e) * invL);
    out[cur++] = (float)kr_ratio;
    out[cur++] = (float)(n_h * invL);
    out[cur++] = (float)gravy_g;
    out[cur++] = (float)(boman_sum * invL);
    out[cur++] = (float)aliphatic;
    out[cur++] = (float)(arom_cnt * invL);
    out[cur++] = (float)(hyd_cnt * invL);
    out[cur++] = (float)(polar_cnt * invL);
    out[cur++] = (float)(n_cys * invL);
    out[cur++] = (float)has_even_cys_ge4;
    out[cur++] = (float)cxc_d;
    out[cur++] = (float)cxxc_d;
    out[cur++] = (float)cxxxc_d;
    out[cur++] = (float)((counts[12] + counts[5]) * invL);

    /* 6. CTD (7 scales x 6 = 42) */
    double inv_t = 1.0 / (double)(L > 1 ? (L - 1) : 1);
    for (int sc = 0; sc < 7; ++sc) {
        const int *lut = CTD_LUT[sc];
        int c0 = 0, c1 = 0, c2 = 0;
        int t01 = 0, t02 = 0, t12 = 0;
        int prev = lut[seq[0]];
        if (prev == 0) c0++; else if (prev == 1) c1++; else c2++;
        for (int i = 1; i < L; ++i) {
            int g = lut[seq[i]];
            if (g == 0) c0++; else if (g == 1) c1++; else c2++;
            if (g != prev) {
                int lo_g = prev < g ? prev : g;
                int hi_g = prev < g ? g : prev;
                if (lo_g == 0 && hi_g == 1) t01++;
                else if (lo_g == 0 && hi_g == 2) t02++;
                else t12++;
            }
            prev = g;
        }
        out[cur++] = (float)(c0 * invL);
        out[cur++] = (float)(c1 * invL);
        out[cur++] = (float)(c2 * invL);
        out[cur++] = (float)(t01 * inv_t);
        out[cur++] = (float)(t02 * inv_t);
        out[cur++] = (float)(t12 * inv_t);
    }

    /* 7. Regional profiles (N-term skipping leading M when L>4, Core, C-term) */
    int off = (L > 4 && seq[0] == 10) ? 1 : 0;
    int L_eff = L - off;
    int k_seg = L_eff / 3;
    if (k_seg < 1) k_seg = 1;
    region_profile(seq, off, k_seg, &out[cur]); cur += 3;
    if (L_eff >= 3 * k_seg && (L_eff - 2 * k_seg) > 0) {
        region_profile(seq, off + k_seg, L_eff - 2 * k_seg, &out[cur]);
    } else {
        region_profile(seq, off, L_eff, &out[cur]);
    }
    cur += 3;
    region_profile(seq, off + L_eff - k_seg, k_seg, &out[cur]);
}

void featurize_batch(
    const uint8_t *flat_seqs,
    const int32_t *offsets,
    const int32_t *lengths,
    int32_t n_seqs,
    float *out_matrix
) {
    init_tables();
    if (n_seqs >= 64) {
        #pragma omp parallel for schedule(static)
        for (int32_t i = 0; i < n_seqs; ++i) {
            featurize_single(flat_seqs + offsets[i], lengths[i], out_matrix + ((size_t)i * N_FEATURES));
        }
    } else {
        for (int32_t i = 0; i < n_seqs; ++i) {
            featurize_single(flat_seqs + offsets[i], lengths[i], out_matrix + ((size_t)i * N_FEATURES));
        }
    }
}
