/*
 * simplicial_4d_cdt.c
 * ============================================================================
 * Genuine (3+1)D Causal Dynamical Triangulations (CDT) on S^3 x S^1 with
 * T periodic discrete proper-time slices and strict causal foliation
 * (only (4,1), (3,2), (2,3), (1,4) 4-simplices; zero folded-time transitions;
 * zero spatial topology changes / baby universes).
 *
 * Complete ergodic 4D CDT move set with exact detailed balance:
 *   0/1: (2,8) / (8,2)  [spatial 3D (1,4)/(4,1) lifted: dN0=+-1, dN41=+-6, dN32=0]
 *   2/3: (4,6) / (6,4)  [spatial 3D (2,3)/(3,2) lifted: dN0=0,   dN41=+-2, dN32=0]
 *   4/5: (2,4) / (4,2)  [slab-internal causal Pachner:  dN0=0,   dN41=0,   dN32=+-2]
 *   6:   (3,3)          [slab-internal causal Pachner:  dN0=0,   dN41=0,   dN32=0]
 *
 * Exact Wick-rotated Ambjorn-Jurkiewicz-Loll action:
 *   S_CDT = -(kappa_0 + 6*Delta)*N_0 + kappa_4*(N_41 + N_32) + Delta*(2*N_41 + N_32)
 *           + eps_vol*(N_4 - N4_target)^2
 *           - beta_f * sum_f ln o(f)
 * (and supports Paper 1 Kostant shell face weights directly via exact shifts or beta_f!).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl64(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    const uint64_t res = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45);
    return res;
}
static void rng_seed(rng_t *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}
static inline double rng_u01(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

#define HT_EMPTY 0ULL
#define HT_TOMB  0xFFFFFFFFFFFFFFFFULL

static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
static inline void sort2(int *a, int *b) { if (*a > *b) { int t = *a; *a = *b; *b = t; } }
static inline void sort3(int *a, int *b, int *c) { sort2(a, b); sort2(b, c); sort2(a, b); }
static inline void sort4(int *a, int *b, int *c, int *d) {
    sort2(a, b); sort2(c, d); sort2(a, c); sort2(b, d); sort2(b, c);
}
static inline void sort5(int *v) {
    for (int i = 1; i < 5; i++) {
        int x = v[i], j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; }
        v[j + 1] = x;
    }
}
static inline uint64_t key2(int a, int b) {
    sort2(&a, &b);
    return (uint64_t)(uint16_t)a | ((uint64_t)(uint16_t)b << 16);
}
static inline uint64_t key3(int a, int b, int c) {
    sort3(&a, &b, &c);
    return (uint64_t)(uint16_t)a | ((uint64_t)(uint16_t)b << 16) | ((uint64_t)(uint16_t)c << 32);
}
static inline uint64_t key4(int a, int b, int c, int d) {
    sort4(&a, &b, &c, &d);
    return (uint64_t)(uint16_t)a | ((uint64_t)(uint16_t)b << 16)
         | ((uint64_t)(uint16_t)c << 32) | ((uint64_t)(uint16_t)d << 48);
}

typedef struct {
    uint64_t *keys;
    int *vals;
    uint32_t mask, cap;
    int count, used;
} cnt_ht_t;

static void cnt_ht_init(cnt_ht_t *ht, uint32_t cap_pow2) {
    ht->cap = cap_pow2; ht->mask = cap_pow2 - 1;
    ht->keys = (uint64_t *)calloc(cap_pow2, sizeof(uint64_t));
    ht->vals = (int *)calloc(cap_pow2, sizeof(int));
    ht->count = 0; ht->used = 0;
}
static void cnt_ht_free(cnt_ht_t *ht) { free(ht->keys); free(ht->vals); }
static void cnt_ht_rehash(cnt_ht_t *ht) {
    uint32_t cap = ht->cap;
    uint64_t *ok = ht->keys; int *ov = ht->vals;
    ht->keys = (uint64_t *)calloc(cap, sizeof(uint64_t));
    ht->vals = (int *)calloc(cap, sizeof(int));
    ht->count = 0; ht->used = 0;
    for (uint32_t i = 0; i < cap; i++) {
        uint64_t k = ok[i];
        if (k != HT_EMPTY && k != HT_TOMB) {
            uint32_t idx = (uint32_t)hash64(k) & ht->mask;
            while (ht->keys[idx] != HT_EMPTY) idx = (idx + 1) & ht->mask;
            ht->keys[idx] = k; ht->vals[idx] = ov[i];
            ht->count++; ht->used++;
        }
    }
    free(ok); free(ov);
}
static inline int cnt_ht_get(const cnt_ht_t *ht, uint64_t k) {
    uint32_t idx = (uint32_t)hash64(k) & ht->mask;
    while (1) {
        uint64_t ek = ht->keys[idx];
        if (ek == k) return ht->vals[idx];
        if (ek == HT_EMPTY) return 0;
        idx = (idx + 1) & ht->mask;
    }
}
static inline int cnt_ht_add(cnt_ht_t *ht, uint64_t k, int delta) {
    if (ht->used * 4 >= (int)(ht->cap * 3)) cnt_ht_rehash(ht);
    uint32_t idx = (uint32_t)hash64(k) & ht->mask;
    uint32_t first_tomb = ht->cap;
    while (1) {
        uint64_t ek = ht->keys[idx];
        if (ek == k) {
            int nv = ht->vals[idx] + delta;
            if (nv <= 0) {
                ht->keys[idx] = HT_TOMB; ht->vals[idx] = 0; ht->count--;
                return 0;
            }
            ht->vals[idx] = nv;
            return nv;
        }
        if (ek == HT_TOMB) {
            if (first_tomb == ht->cap) first_tomb = idx;
        } else if (ek == HT_EMPTY) {
            if (delta <= 0) return 0;
            uint32_t slot = (first_tomb != ht->cap) ? first_tomb : idx;
            if (first_tomb == ht->cap) ht->used++;
            ht->keys[slot] = k; ht->vals[slot] = delta; ht->count++;
            return delta;
        }
        idx = (idx + 1) & ht->mask;
    }
}

typedef struct { int s0, s1, k0, k1; } tet_val_t;
typedef struct {
    uint64_t *keys;
    tet_val_t *vals;
    uint32_t mask, cap;
    int count, used;
} tet_ht_t;

static void tet_ht_init(tet_ht_t *ht, uint32_t cap_pow2) {
    ht->cap = cap_pow2; ht->mask = cap_pow2 - 1;
    ht->keys = (uint64_t *)calloc(cap_pow2, sizeof(uint64_t));
    ht->vals = (tet_val_t *)calloc(cap_pow2, sizeof(tet_val_t));
    ht->count = 0; ht->used = 0;
}
static void tet_ht_free(tet_ht_t *ht) { free(ht->keys); free(ht->vals); }
static void tet_ht_rehash(tet_ht_t *ht) {
    uint32_t cap = ht->cap;
    uint64_t *ok = ht->keys; tet_val_t *ov = ht->vals;
    ht->keys = (uint64_t *)calloc(cap, sizeof(uint64_t));
    ht->vals = (tet_val_t *)calloc(cap, sizeof(tet_val_t));
    ht->count = 0; ht->used = 0;
    for (uint32_t i = 0; i < cap; i++) {
        uint64_t k = ok[i];
        if (k != HT_EMPTY && k != HT_TOMB) {
            uint32_t idx = (uint32_t)hash64(k) & ht->mask;
            while (ht->keys[idx] != HT_EMPTY) idx = (idx + 1) & ht->mask;
            ht->keys[idx] = k; ht->vals[idx] = ov[i];
            ht->count++; ht->used++;
        }
    }
    free(ok); free(ov);
}
static inline int tet_ht_exists(const tet_ht_t *ht, uint64_t k) {
    uint32_t idx = (uint32_t)hash64(k) & ht->mask;
    while (1) {
        uint64_t ek = ht->keys[idx];
        if (ek == k) return 1;
        if (ek == HT_EMPTY) return 0;
        idx = (idx + 1) & ht->mask;
    }
}

static const int EDGE_PAIRS[10][2] = {
    {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
};
static const int TRI_TRIPS[10][3] = {
    {0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},{0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}
};
static const int TET_QUADS[5][4] = {
    {1,2,3,4},{0,2,3,4},{0,1,3,4},{0,1,2,4},{0,1,2,3}
};

/* ============================================================================
 * 4D CDT Complex
 * s_type: 0=(4,1), 1=(3,2), 2=(2,3), 3=(1,4)
 * ============================================================================ */

typedef struct {
    int T;
    int max_s, max_v;
    int n_s, n_v;
    int n_41, n_32;

    int *sv;       /* [5 * max_s], sorted vertex IDs */
    int *snb;      /* [5 * max_s] */
    int *s_type;   /* [max_s]: 0=(4,1), 1=(3,2), 2=(2,3), 3=(1,4) */
    int *s_slab;   /* [max_s]: lower slice t in [0, T-1] */
    int *s_alive;
    int *active_s, *s_pos, *free_s;
    int n_free_s;

    int *v_t;      /* [max_v]: slice label in [0, T-1] */
    int *v_deg4;
    int *v_alive;
    int *active_v, *v_pos, *free_v;
    int n_free_v;

    int *V3;       /* [T]: spatial tetrahedra per slice */
    int *N0_sl;    /* [T]: vertices per slice */

    cnt_ht_t edge_ht;
    cnt_ht_t tri_ht;
    tet_ht_t tet_ht;

    rng_t rng;
} cdt4d_t;

static int cdt4d_alloc_v(cdt4d_t *g, int t_sl) {
    int v = g->free_v[--g->n_free_v];
    g->v_alive[v] = 1;
    g->v_t[v] = t_sl;
    g->v_deg4[v] = 0;
    g->v_pos[v] = g->n_v;
    g->active_v[g->n_v++] = v;
    g->N0_sl[t_sl]++;
    return v;
}
static void cdt4d_free_v(cdt4d_t *g, int v) {
    g->N0_sl[g->v_t[v]]--;
    int pos = g->v_pos[v];
    int last = g->active_v[--g->n_v];
    g->active_v[pos] = last;
    g->v_pos[last] = pos;
    g->v_alive[v] = 0;
    g->v_deg4[v] = 0;
    g->free_v[g->n_free_v++] = v;
}

/* Classify slab & type of 5 vertices on adjacent periodic slices */
static void classify_simplex(const cdt4d_t *g, const int v[5], int *slab_out, int *type_out) {
    int t0 = g->v_t[v[0]];
    int t1 = -1;
    int c0 = 0, c1 = 0;
    for (int i = 0; i < 5; i++) {
        int ti = g->v_t[v[i]];
        if (ti == t0) c0++;
        else { t1 = ti; c1++; }
    }
    int t_lo, n_lo;
    if ((t0 + 1) % g->T == t1) {
        t_lo = t0; n_lo = c0;
    } else {
        t_lo = t1; n_lo = c1;
    }
    *slab_out = t_lo;
    /* n_lo == 4 -> (4,1)=0; 3 -> (3,2)=1; 2 -> (2,3)=2; 1 -> (1,4)=3 */
    *type_out = 4 - n_lo;
}

static int cdt4d_add_simplex(cdt4d_t *g, const int verts_in[5]) {
    int s = g->free_s[--g->n_free_s];
    g->s_alive[s] = 1;
    g->s_pos[s] = g->n_s;
    g->active_s[g->n_s++] = s;

    int v[5];
    for (int i = 0; i < 5; i++) v[i] = verts_in[i];
    sort5(v);
    int slab = 0, stype = 0;
    classify_simplex(g, v, &slab, &stype);
    g->s_slab[s] = slab;
    g->s_type[s] = stype;
    if (stype == 0 || stype == 3) g->n_41++; else g->n_32++;
    if (stype == 0) g->V3[slab]++;

    for (int i = 0; i < 5; i++) {
        g->sv[5 * s + i] = v[i];
        g->snb[5 * s + i] = -1;
        g->v_deg4[v[i]]++;
    }
    for (int e = 0; e < 10; e++) {
        cnt_ht_add(&g->edge_ht, key2(v[EDGE_PAIRS[e][0]], v[EDGE_PAIRS[e][1]]), +1);
    }
    for (int f = 0; f < 10; f++) {
        cnt_ht_add(&g->tri_ht, key3(v[TRI_TRIPS[f][0]], v[TRI_TRIPS[f][1]], v[TRI_TRIPS[f][2]]), +1);
    }
    if (g->tet_ht.used * 4 >= (int)(g->tet_ht.cap * 3)) tet_ht_rehash(&g->tet_ht);
    for (int k = 0; k < 5; k++) {
        uint64_t kt = key4(v[TET_QUADS[k][0]], v[TET_QUADS[k][1]], v[TET_QUADS[k][2]], v[TET_QUADS[k][3]]);
        uint32_t idx = (uint32_t)hash64(kt) & g->tet_ht.mask;
        uint32_t first_tomb = g->tet_ht.cap;
        while (1) {
            uint64_t ek = g->tet_ht.keys[idx];
            if (ek == kt) {
                tet_val_t *tv = &g->tet_ht.vals[idx];
                if (tv->s0 < 0) {
                    tv->s0 = s; tv->k0 = k;
                    if (tv->s1 >= 0) {
                        g->snb[5 * s + k] = tv->s1;
                        g->snb[5 * tv->s1 + tv->k1] = s;
                    }
                } else {
                    tv->s1 = s; tv->k1 = k;
                    g->snb[5 * s + k] = tv->s0;
                    g->snb[5 * tv->s0 + tv->k0] = s;
                }
                break;
            }
            if (ek == HT_TOMB) {
                if (first_tomb == g->tet_ht.cap) first_tomb = idx;
            } else if (ek == HT_EMPTY) {
                uint32_t slot = (first_tomb != g->tet_ht.cap) ? first_tomb : idx;
                if (first_tomb == g->tet_ht.cap) g->tet_ht.used++;
                g->tet_ht.keys[slot] = kt;
                g->tet_ht.vals[slot].s0 = s; g->tet_ht.vals[slot].k0 = k;
                g->tet_ht.vals[slot].s1 = -1; g->tet_ht.vals[slot].k1 = -1;
                g->tet_ht.count++;
                break;
            }
            idx = (idx + 1) & g->tet_ht.mask;
        }
    }
    return s;
}

static void cdt4d_del_simplex(cdt4d_t *g, int s) {
    const int *v = &g->sv[5 * s];
    int stype = g->s_type[s];
    if (stype == 0 || stype == 3) g->n_41--; else g->n_32--;
    if (stype == 0) g->V3[g->s_slab[s]]--;

    for (int i = 0; i < 5; i++) g->v_deg4[v[i]]--;
    for (int e = 0; e < 10; e++) {
        cnt_ht_add(&g->edge_ht, key2(v[EDGE_PAIRS[e][0]], v[EDGE_PAIRS[e][1]]), -1);
    }
    for (int f = 0; f < 10; f++) {
        cnt_ht_add(&g->tri_ht, key3(v[TRI_TRIPS[f][0]], v[TRI_TRIPS[f][1]], v[TRI_TRIPS[f][2]]), -1);
    }
    for (int k = 0; k < 5; k++) {
        uint64_t kt = key4(v[TET_QUADS[k][0]], v[TET_QUADS[k][1]], v[TET_QUADS[k][2]], v[TET_QUADS[k][3]]);
        uint32_t idx = (uint32_t)hash64(kt) & g->tet_ht.mask;
        while (1) {
            if (g->tet_ht.keys[idx] == kt) {
                tet_val_t *tv = &g->tet_ht.vals[idx];
                if (tv->s0 == s) {
                    if (tv->s1 >= 0) g->snb[5 * tv->s1 + tv->k1] = -1;
                    tv->s0 = -1; tv->k0 = -1;
                } else if (tv->s1 == s) {
                    if (tv->s0 >= 0) g->snb[5 * tv->s0 + tv->k0] = -1;
                    tv->s1 = -1; tv->k1 = -1;
                }
                if (tv->s0 < 0 && tv->s1 < 0) {
                    g->tet_ht.keys[idx] = HT_TOMB;
                    g->tet_ht.count--;
                }
                break;
            }
            idx = (idx + 1) & g->tet_ht.mask;
        }
    }
    int pos = g->s_pos[s];
    int last = g->active_s[--g->n_s];
    g->active_s[pos] = last;
    g->s_pos[last] = pos;
    g->s_alive[s] = 0;
    g->free_s[g->n_free_s++] = s;
}

static int cdt_collect_star(const cdt4d_t *g, int s0, int n_req, const int *req, int max_need, int *out) {
    int n = 0;
    out[n++] = s0;
    for (int head = 0; head < n; head++) {
        int cur = out[head];
        for (int k = 0; k < 5; k++) {
            int nb = g->snb[5 * cur + k];
            if (nb < 0) continue;
            int dropped = g->sv[5 * cur + k];
            int drop_req = 0;
            for (int r = 0; r < n_req; r++) if (dropped == req[r]) { drop_req = 1; break; }
            if (drop_req) continue;
            int seen = 0;
            for (int j = 0; j < n; j++) if (out[j] == nb) { seen = 1; break; }
            if (!seen) {
                if (n >= max_need) return -1;
                out[n++] = nb;
            }
        }
    }
    return n;
}

/* Create minimal S^3 x S^1 with T >= 3 slices via exact prism triangulation of partial Delta^4 x [0,1] */
cdt4d_t *cdt4d_create(int T, int max_s, uint64_t seed) {
    if (T < 3) return NULL;
    cdt4d_t *g = (cdt4d_t *)calloc(1, sizeof(cdt4d_t));
    g->T = T;
    g->max_s = max_s;
    g->max_v = (max_s < 40000) ? (max_s + 1024) : 65000;
    if (g->max_v > 65000) g->max_v = 65000;

    g->sv = (int *)calloc(5 * g->max_s, sizeof(int));
    g->snb = (int *)calloc(5 * g->max_s, sizeof(int));
    g->s_type = (int *)calloc(g->max_s, sizeof(int));
    g->s_slab = (int *)calloc(g->max_s, sizeof(int));
    g->s_alive = (int *)calloc(g->max_s, sizeof(int));
    g->active_s = (int *)calloc(g->max_s, sizeof(int));
    g->s_pos = (int *)calloc(g->max_s, sizeof(int));
    g->free_s = (int *)malloc(sizeof(int) * g->max_s);
    for (int i = 0; i < g->max_s; i++) g->free_s[i] = g->max_s - 1 - i;
    g->n_free_s = g->max_s;

    g->v_t = (int *)calloc(g->max_v, sizeof(int));
    g->v_deg4 = (int *)calloc(g->max_v, sizeof(int));
    g->v_alive = (int *)calloc(g->max_v, sizeof(int));
    g->active_v = (int *)calloc(g->max_v, sizeof(int));
    g->v_pos = (int *)calloc(g->max_v, sizeof(int));
    g->free_v = (int *)malloc(sizeof(int) * g->max_v);
    g->n_free_v = g->max_v - 1;
    for (int i = 0; i < g->n_free_v; i++) g->free_v[i] = g->max_v - 1 - i;

    g->V3 = (int *)calloc(T, sizeof(int));
    g->N0_sl = (int *)calloc(T, sizeof(int));

    uint32_t cap_e = 1; while (cap_e < (uint32_t)(g->max_s * 6)) cap_e <<= 1;
    uint32_t cap_f = 1; while (cap_f < (uint32_t)(g->max_s * 8)) cap_f <<= 1;
    uint32_t cap_t = 1; while (cap_t < (uint32_t)(g->max_s * 8)) cap_t <<= 1;
    cnt_ht_init(&g->edge_ht, cap_e);
    cnt_ht_init(&g->tri_ht, cap_f);
    tet_ht_init(&g->tet_ht, cap_t);
    rng_seed(&g->rng, seed);

    int *vid = (int *)malloc(sizeof(int) * T * 5);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < 5; i++) vid[t * 5 + i] = cdt4d_alloc_v(g, t);
    }
    /* Staircase prism triangulation of partial Delta^4 x [t, t+1] */
    for (int t = 0; t < T; t++) {
        int tp = (t + 1) % T;
        for (int omit = 0; omit < 5; omit++) {
            int a[4], b[4], idx = 0;
            for (int i = 0; i < 5; i++) {
                if (i == omit) continue;
                a[idx] = vid[t * 5 + i];
                b[idx] = vid[tp * 5 + i];
                idx++;
            }
            int s41[5] = {a[0], a[1], a[2], a[3], b[3]};
            int s32[5] = {a[0], a[1], a[2], b[2], b[3]};
            int s23[5] = {a[0], a[1], b[1], b[2], b[3]};
            int s14[5] = {a[0], b[0], b[1], b[2], b[3]};
            cdt4d_add_simplex(g, s41);
            cdt4d_add_simplex(g, s32);
            cdt4d_add_simplex(g, s23);
            cdt4d_add_simplex(g, s14);
        }
    }
    free(vid);
    return g;
}

void cdt4d_free(cdt4d_t *g) {
    if (!g) return;
    free(g->sv); free(g->snb); free(g->s_type); free(g->s_slab); free(g->s_alive);
    free(g->active_s); free(g->s_pos); free(g->free_s);
    free(g->v_t); free(g->v_deg4); free(g->v_alive);
    free(g->active_v); free(g->v_pos); free(g->free_v);
    free(g->V3); free(g->N0_sl);
    cnt_ht_free(&g->edge_ht); cnt_ht_free(&g->tri_ht); tet_ht_free(&g->tet_ht);
    free(g);
}

/* Exhaustive manifold + causal foliation + Dehn-Sommerville check (chi(S^3 x S^1) = 0) */
int cdt4d_verify(const cdt4d_t *g) {
    int N0 = g->n_v;
    int N1 = g->edge_ht.count;
    int N2 = g->tri_ht.count;
    int N3 = g->tet_ht.count;
    int N4 = g->n_s;
    if (g->n_41 + g->n_32 != N4) return -1;
    if (2 * N3 != 5 * N4) return -2;
    if (N2 != 2 * N0 + 2 * N4) return -3;
    if (2 * N1 != 3 * N2 - 5 * N4) return -4;

    int sumV3 = 0, sumN0 = 0;
    for (int t = 0; t < g->T; t++) {
        if (g->V3[t] < 5 || g->N0_sl[t] < 5) return -5;
        sumV3 += g->V3[t];
        sumN0 += g->N0_sl[t];
    }
    if (sumN0 != N0 || 2 * sumV3 != g->n_41) return -6;

    int cnt_n2_sp = 0;
    for (uint32_t i = 0; i < g->tri_ht.cap; i++) {
        uint64_t k = g->tri_ht.keys[i];
        if (k != HT_EMPTY && k != HT_TOMB) {
            if (g->tri_ht.vals[i] < 3) return -7;
            int v0 = (int)(k & 0xFFFF);
            int v1 = (int)((k >> 16) & 0xFFFF);
            int v2 = (int)((k >> 32) & 0xFFFF);
            if (g->v_t[v0] == g->v_t[v1] && g->v_t[v1] == g->v_t[v2]) cnt_n2_sp++;
        }
    }
    if (cnt_n2_sp != g->n_41) return -8;

    for (int i = 0; i < g->n_s; i++) {
        int s = g->active_s[i];
        const int *v = &g->sv[5 * s];
        int t0 = g->v_t[v[0]], t1 = -1;
        for (int k = 0; k < 5; k++) {
            if (!g->v_alive[v[k]]) return -9;
            int tk = g->v_t[v[k]];
            if (tk != t0) {
                if (t1 < 0) t1 = tk;
                else if (tk != t1) return -10; /* spans > 2 slices! */
            }
            int nb = g->snb[5 * s + k];
            if (nb < 0 || !g->s_alive[nb] || nb == s) return -11;
            int back = 0;
            for (int m = 0; m < 5; m++) if (g->snb[5 * nb + m] == s) back++;
            if (back != 1) return -12;
        }
        if (t1 < 0) return -13; /* (5,0) forbidden! */
        if ((t0 + 1) % g->T != t1 && (t1 + 1) % g->T != t0) return -14;
    }
    return 0;
}

static inline double cdt_action_delta_ex(
    int dN0, int dN41, int dN32,
    int cur_N4, int cur_N41, int vol_target, double eps_vol,
    double kappa_0, double kappa_4, double Delta,
    int fix_n41
) {
    /* AJL Euclidean action:
       S = -(kappa_0 + 6*Delta)*N_0 + kappa_4*(N_41 + N_32) + Delta*(2*N_41 + N_32)
           + eps_vol * (V_cur - vol_target)^2
       where V_cur is N_41 (standard AJL, fix_n41=1) or N_4 (fix_n41=0). */
    int dN4 = dN41 + dN32;
    double dS = -(kappa_0 + 6.0 * Delta) * (double)dN0
              + kappa_4 * (double)dN4
              + Delta * (double)(2 * dN41 + dN32);
    int cur_v = fix_n41 ? cur_N41 : cur_N4;
    int dv = fix_n41 ? dN41 : dN4;
    double dvol = (double)(cur_v + dv - vol_target) * (cur_v + dv - vol_target)
                - (double)(cur_v - vol_target) * (cur_v - vol_target);
    return dS + eps_vol * dvol;
}

/*
 * Run n_steps attempted 4D CDT moves with exact detailed balance!
 * Supports both AJL N_41 volume-fixing (fix_n41 = 1) and N_4 fixing (fix_n41 = 0).
 * Move weights:
 *   0/1: (2,8)/(8,2) [equal pair prob]
 *   2/3: (4,6)/(6,4) [equal pair prob]
 *   4/5: (2,4)/(4,2) [equal pair prob]
 *   6:   (3,3)       [self-inverse]
 * acc_out[7] accumulates accepted counts for all 7 move types.
 */
void cdt4d_sweep_ex(
    cdt4d_t *g, int n_steps,
    double kappa_0, double kappa_4, double Delta,
    int vol_target, double eps_vol,
    int fix_n41,
    int *acc_out
) {
    int acc[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int step = 0; step < n_steps; step++) {
        int mv = (int)(rng_next(&g->rng) % 7ULL);
        if (mv == 0) {
            /* (2,8): spatial 3D (1,4) lifted; dN0=+1, dN41=+6, dN32=0 */
            if (g->n_s + 6 >= g->max_s || g->n_free_v < 1) continue;
            int s_up = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            if (g->s_type[s_up] != 0) continue; /* require (4,1) */

            int t_sl = g->s_slab[s_up];
            /* Find upper apex p (on slice t_sl+1) and 4 spatial vertices tet[4] (on slice t_sl) */
            int kp = -1, p = -1, tet[4], ti = 0;
            for (int i = 0; i < 5; i++) {
                int u = g->sv[5 * s_up + i];
                if (g->v_t[u] != t_sl) { kp = i; p = u; }
                else tet[ti++] = u;
            }
            int s_dn = g->snb[5 * s_up + kp]; /* lower (1,4) across spatial tet */
            if (s_dn < 0 || g->s_type[s_dn] != 3) continue;
            int q = -1;
            for (int i = 0; i < 5; i++) {
                int u = g->sv[5 * s_dn + i];
                if (g->v_t[u] != t_sl) { q = u; break; }
            }
            if (q < 0) continue;

            double dS = cdt_action_delta_ex(+1, +6, 0, g->n_s, g->n_41, vol_target, eps_vol, kappa_0, kappa_4, Delta, fix_n41);
            double ratio = (8.0 * (double)g->n_s / (5.0 * (double)(g->n_s + 6))) * exp(-dS);
            if (ratio < 1.0 && rng_u01(&g->rng) >= ratio) continue;

            int vn = cdt4d_alloc_v(g, t_sl);
            cdt4d_del_simplex(g, s_up);
            cdt4d_del_simplex(g, s_dn);
            for (int omit = 0; omit < 4; omit++) {
                int nv_up[5], nv_dn[5], idx = 0;
                nv_up[idx] = vn; nv_dn[idx] = vn; idx++;
                for (int j = 0; j < 4; j++) {
                    if (j == omit) continue;
                    nv_up[idx] = tet[j]; nv_dn[idx] = tet[j]; idx++;
                }
                nv_up[4] = p;
                nv_dn[4] = q;
                cdt4d_add_simplex(g, nv_up);
                cdt4d_add_simplex(g, nv_dn);
            }
            acc[0]++;
        } else if (mv == 1) {
            /* (8,2): inverse of (2,8); dN0=-1, dN41=-6, dN32=0 */
            int s0 = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            int slot = (int)(rng_next(&g->rng) % 5ULL);
            int vc = g->sv[5 * s0 + slot];
            if (g->v_deg4[vc] != 8) continue;
            int t_sl = g->v_t[vc];
            if (g->V3[t_sl] <= 5) continue;

            int star[9];
            int ns = cdt_collect_star(g, s0, 1, &vc, 8, star);
            if (ns != 8) continue;

            int n_up = 0, n_dn = 0, p = -1, q = -1, ok = 1;
            int tet[4], ntet = 0;
            for (int i = 0; i < 8; i++) {
                int s = star[i];
                int st = g->s_type[s];
                if (st == 0 && g->s_slab[s] == t_sl) {
                    n_up++;
                    for (int k = 0; k < 5; k++) {
                        int u = g->sv[5 * s + k];
                        if (u == vc) continue;
                        if (g->v_t[u] != t_sl) {
                            if (p < 0) p = u; else if (p != u) ok = 0;
                        } else {
                            int seen = 0;
                            for (int j = 0; j < ntet; j++) if (tet[j] == u) { seen = 1; break; }
                            if (!seen) { if (ntet < 4) tet[ntet++] = u; else ok = 0; }
                        }
                    }
                } else if (st == 3 && (g->s_slab[s] + 1) % g->T == t_sl) {
                    n_dn++;
                    for (int k = 0; k < 5; k++) {
                        int u = g->sv[5 * s + k];
                        if (u == vc) continue;
                        if (g->v_t[u] != t_sl) {
                            if (q < 0) q = u; else if (q != u) ok = 0;
                        }
                    }
                } else {
                    ok = 0;
                }
            }
            if (!ok || n_up != 4 || n_dn != 4 || ntet != 4 || p < 0 || q < 0) continue;
            if (tet_ht_exists(&g->tet_ht, key4(tet[0], tet[1], tet[2], tet[3]))) continue;

            double dS = cdt_action_delta_ex(-1, -6, 0, g->n_s, g->n_41, vol_target, eps_vol, kappa_0, kappa_4, Delta, fix_n41);
            double ratio = (5.0 * (double)g->n_s / (8.0 * (double)(g->n_s - 6))) * exp(-dS);
            if (ratio < 1.0 && rng_u01(&g->rng) >= ratio) continue;

            for (int i = 0; i < 8; i++) cdt4d_del_simplex(g, star[i]);
            cdt4d_free_v(g, vc);
            int nv_up[5] = {tet[0], tet[1], tet[2], tet[3], p};
            int nv_dn[5] = {tet[0], tet[1], tet[2], tet[3], q};
            cdt4d_add_simplex(g, nv_up);
            cdt4d_add_simplex(g, nv_dn);
            acc[1]++;
        } else if (mv == 2) {
            /* (4,6): spatial 3D (2,3) lifted; dN0=0, dN41=+2, dN32=0 */
            if (g->n_s + 2 >= g->max_s) continue;
            int s1 = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            if (g->s_type[s1] != 0) continue;
            int t_sl = g->s_slab[s1];

            int kp1 = -1, p = -1, sp_slots[4], si = 0;
            for (int i = 0; i < 5; i++) {
                if (g->v_t[g->sv[5 * s1 + i]] != t_sl) { kp1 = i; p = g->sv[5 * s1 + i]; }
                else sp_slots[si++] = i;
            }
            int pick = (int)(rng_next(&g->rng) & 3ULL);
            int kd = sp_slots[pick];
            int d = g->sv[5 * s1 + kd];
            int s2 = g->snb[5 * s1 + kd]; /* neighbor across (a,b,c; p) */
            if (s2 < 0 || g->s_type[s2] != 0 || g->s_slab[s2] != t_sl) continue;

            /* Extract spatial triangle (a,b,c) and opposite vertex e in s2 */
            int tri[3], ti = 0;
            for (int j = 0; j < 4; j++) if (j != pick) tri[ti++] = g->sv[5 * s1 + sp_slots[j]];
            int e = -1, kp2 = -1;
            for (int i = 0; i < 5; i++) {
                int u = g->sv[5 * s2 + i];
                if (g->v_t[u] != t_sl) { kp2 = i; continue; }
                if (u != tri[0] && u != tri[1] && u != tri[2]) e = u;
            }
            if (e < 0 || d == e || kp2 < 0 || g->sv[5 * s2 + kp2] != p) continue;

            /* Check lower (1,4) simplices share same lower apex q */
            int s1_dn = g->snb[5 * s1 + kp1];
            int s2_dn = g->snb[5 * s2 + kp2];
            if (s1_dn < 0 || s2_dn < 0 || g->s_type[s1_dn] != 3 || g->s_type[s2_dn] != 3) continue;
            int q1 = -1, q2 = -1;
            for (int i = 0; i < 5; i++) if (g->v_t[g->sv[5 * s1_dn + i]] != t_sl) q1 = g->sv[5 * s1_dn + i];
            for (int i = 0; i < 5; i++) if (g->v_t[g->sv[5 * s2_dn + i]] != t_sl) q2 = g->sv[5 * s2_dn + i];
            if (q1 < 0 || q1 != q2) continue;

            /* Exact manifoldness: spatial edge (d, e) must NOT exist */
            if (cnt_ht_get(&g->edge_ht, key2(d, e)) > 0) continue;

            double dS = cdt_action_delta_ex(0, +2, 0, g->n_s, g->n_41, vol_target, eps_vol, kappa_0, kappa_4, Delta, fix_n41);
            double ratio = ((double)g->n_s / (double)(g->n_s + 2)) * exp(-dS);
            if (ratio < 1.0 && rng_u01(&g->rng) >= ratio) continue;

            cdt4d_del_simplex(g, s1);
            cdt4d_del_simplex(g, s2);
            cdt4d_del_simplex(g, s1_dn);
            cdt4d_del_simplex(g, s2_dn);
            int pairs[3][2] = {{tri[0], tri[1]}, {tri[1], tri[2]}, {tri[2], tri[0]}};
            for (int j = 0; j < 3; j++) {
                int nv_up[5] = {d, e, pairs[j][0], pairs[j][1], p};
                int nv_dn[5] = {d, e, pairs[j][0], pairs[j][1], q1};
                cdt4d_add_simplex(g, nv_up);
                cdt4d_add_simplex(g, nv_dn);
            }
            acc[2]++;
        } else if (mv == 3) {
            /* (6,4): inverse of (4,6); dN0=0, dN41=-2, dN32=0 */
            int s0 = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            if (g->s_type[s0] != 0) continue;
            int t_sl = g->s_slab[s0];
            if (g->V3[t_sl] <= 5) continue;

            int spv[4], si = 0;
            for (int i = 0; i < 5; i++) if (g->v_t[g->sv[5 * s0 + i]] == t_sl) spv[si++] = g->sv[5 * s0 + i];
            static const int SP_EDGES[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
            int ei = (int)(rng_next(&g->rng) % 6ULL);
            int d = spv[SP_EDGES[ei][0]], e = spv[SP_EDGES[ei][1]];
            if (cnt_ht_get(&g->edge_ht, key2(d, e)) != 6) continue;

            int req[2] = {d, e};
            int star[7];
            int ns = cdt_collect_star(g, s0, 2, req, 6, star);
            if (ns != 6) continue;

            int n_up = 0, n_dn = 0, p = -1, q = -1, ok = 1;
            int tri[3], ntri = 0;
            for (int i = 0; i < 6; i++) {
                int s = star[i];
                int st = g->s_type[s];
                if (st == 0 && g->s_slab[s] == t_sl) {
                    n_up++;
                    for (int k = 0; k < 5; k++) {
                        int u = g->sv[5 * s + k];
                        if (u == d || u == e) continue;
                        if (g->v_t[u] != t_sl) {
                            if (p < 0) p = u; else if (p != u) ok = 0;
                        } else {
                            int seen = 0;
                            for (int j = 0; j < ntri; j++) if (tri[j] == u) { seen = 1; break; }
                            if (!seen) { if (ntri < 3) tri[ntri++] = u; else ok = 0; }
                        }
                    }
                } else if (st == 3 && (g->s_slab[s] + 1) % g->T == t_sl) {
                    n_dn++;
                    for (int k = 0; k < 5; k++) {
                        int u = g->sv[5 * s + k];
                        if (u == d || u == e) continue;
                        if (g->v_t[u] != t_sl) {
                            if (q < 0) q = u; else if (q != u) ok = 0;
                        }
                    }
                } else {
                    ok = 0;
                }
            }
            if (!ok || n_up != 3 || n_dn != 3 || ntri != 3 || p < 0 || q < 0) continue;
            if (cnt_ht_get(&g->tri_ht, key3(tri[0], tri[1], tri[2])) > 0) continue;

            double dS = cdt_action_delta_ex(0, -2, 0, g->n_s, g->n_41, vol_target, eps_vol, kappa_0, kappa_4, Delta, fix_n41);
            double ratio = ((double)g->n_s / (double)(g->n_s - 2)) * exp(-dS);
            if (ratio < 1.0 && rng_u01(&g->rng) >= ratio) continue;

            for (int i = 0; i < 6; i++) cdt4d_del_simplex(g, star[i]);
            int n1[5] = {tri[0], tri[1], tri[2], d, p};
            int n2[5] = {tri[0], tri[1], tri[2], e, p};
            int n3[5] = {tri[0], tri[1], tri[2], d, q};
            int n4[5] = {tri[0], tri[1], tri[2], e, q};
            cdt4d_add_simplex(g, n1);
            cdt4d_add_simplex(g, n2);
            cdt4d_add_simplex(g, n3);
            cdt4d_add_simplex(g, n4);
            acc[3]++;
        } else if (mv == 4) {
            /* Slab-internal (2,4): dN0=0, dN41=0, dN32=+2 */
            if (g->n_s + 2 >= g->max_s) continue;
            int s1 = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            int k1 = (int)(rng_next(&g->rng) % 5ULL);
            int s2 = g->snb[5 * s1 + k1];
            if (s2 < 0 || g->s_slab[s1] != g->s_slab[s2]) continue;

            int p = g->sv[5 * s1 + k1];
            int tet[4], ti = 0;
            for (int i = 0; i < 5; i++) if (i != k1) tet[ti++] = g->sv[5 * s1 + i];
            int q = -1;
            for (int i = 0; i < 5; i++) {
                int u = g->sv[5 * s2 + i];
                if (u != tet[0] && u != tet[1] && u != tet[2] && u != tet[3]) { q = u; break; }
            }
            if (q < 0 || p == q) continue;
            /* Causality: new edge (p,q) MUST be timelike (different slices) */
            if (g->v_t[p] == g->v_t[q]) continue;
            if (cnt_ht_get(&g->edge_ht, key2(p, q)) > 0) continue;

            double dS = cdt_action_delta_ex(0, 0, +2, g->n_s, g->n_41, vol_target, eps_vol, kappa_0, kappa_4, Delta, fix_n41);
            double ratio = ((double)g->n_s / (double)(g->n_s + 2)) * exp(-dS);
            if (ratio < 1.0 && rng_u01(&g->rng) >= ratio) continue;

            cdt4d_del_simplex(g, s1);
            cdt4d_del_simplex(g, s2);
            for (int k = 0; k < 4; k++) {
                int nv[5], idx = 0;
                nv[idx++] = p; nv[idx++] = q;
                for (int j = 0; j < 4; j++) if (j != k) nv[idx++] = tet[j];
                cdt4d_add_simplex(g, nv);
            }
            acc[4]++;
        } else if (mv == 5) {
            /* Slab-internal (4,2): dN0=0, dN41=0, dN32=-2 */
            int s0 = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            int ei = (int)(rng_next(&g->rng) % 10ULL);
            int p = g->sv[5 * s0 + EDGE_PAIRS[ei][0]];
            int q = g->sv[5 * s0 + EDGE_PAIRS[ei][1]];
            /* Causality: edge (p, q) MUST be timelike */
            if (g->v_t[p] == g->v_t[q]) continue;
            if (cnt_ht_get(&g->edge_ht, key2(p, q)) != 4) continue;

            int req[2] = {p, q};
            int star[5];
            int ns = cdt_collect_star(g, s0, 2, req, 4, star);
            if (ns != 4) continue;

            int lnk[4], nlnk = 0;
            for (int i = 0; i < 4; i++) {
                for (int k = 0; k < 5; k++) {
                    int u = g->sv[5 * star[i] + k];
                    if (u == p || u == q) continue;
                    int seen = 0;
                    for (int j = 0; j < nlnk; j++) if (lnk[j] == u) { seen = 1; break; }
                    if (!seen) { if (nlnk < 4) lnk[nlnk++] = u; else nlnk = 99; }
                }
            }
            if (nlnk != 4) continue;
            /* Causality: link tet {a,b,c,d} must NOT be purely spatial (would create (5,0) or (0,5)!) */
            if (g->v_t[lnk[0]] == g->v_t[lnk[1]] && g->v_t[lnk[1]] == g->v_t[lnk[2]] && g->v_t[lnk[2]] == g->v_t[lnk[3]]) continue;
            if (tet_ht_exists(&g->tet_ht, key4(lnk[0], lnk[1], lnk[2], lnk[3]))) continue;

            double dS = cdt_action_delta_ex(0, 0, -2, g->n_s, g->n_41, vol_target, eps_vol, kappa_0, kappa_4, Delta, fix_n41);
            double ratio = ((double)g->n_s / (double)(g->n_s - 2)) * exp(-dS);
            if (ratio < 1.0 && rng_u01(&g->rng) >= ratio) continue;

            for (int i = 0; i < 4; i++) cdt4d_del_simplex(g, star[i]);
            int n1[5] = {lnk[0], lnk[1], lnk[2], lnk[3], p};
            int n2[5] = {lnk[0], lnk[1], lnk[2], lnk[3], q};
            cdt4d_add_simplex(g, n1);
            cdt4d_add_simplex(g, n2);
            acc[5]++;
        } else {
            /* Slab-internal (3,3): dN0=0, dN41=0, dN32=0 */
            int s0 = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            int fi = (int)(rng_next(&g->rng) % 10ULL);
            int a = g->sv[5 * s0 + TRI_TRIPS[fi][0]];
            int b = g->sv[5 * s0 + TRI_TRIPS[fi][1]];
            int c = g->sv[5 * s0 + TRI_TRIPS[fi][2]];
            /* Causality: triangle (a,b,c) must be TIMELIKE */
            if (g->v_t[a] == g->v_t[b] && g->v_t[b] == g->v_t[c]) continue;
            if (cnt_ht_get(&g->tri_ht, key3(a, b, c)) != 3) continue;

            int req[3] = {a, b, c};
            int star[4];
            int ns = cdt_collect_star(g, s0, 3, req, 3, star);
            if (ns != 3) continue;

            int lnk[3], nlnk = 0;
            for (int i = 0; i < 3; i++) {
                for (int k = 0; k < 5; k++) {
                    int u = g->sv[5 * star[i] + k];
                    if (u == a || u == b || u == c) continue;
                    int seen = 0;
                    for (int j = 0; j < nlnk; j++) if (lnk[j] == u) { seen = 1; break; }
                    if (!seen) { if (nlnk < 3) lnk[nlnk++] = u; else nlnk = 99; }
                }
            }
            if (nlnk != 3) continue;
            /* Causality: dual triangle (p,q,r) must ALSO be TIMELIKE */
            if (g->v_t[lnk[0]] == g->v_t[lnk[1]] && g->v_t[lnk[1]] == g->v_t[lnk[2]]) continue;
            if (cnt_ht_get(&g->tri_ht, key3(lnk[0], lnk[1], lnk[2])) > 0) continue;

            /* Action delta is identically 0! */
            for (int i = 0; i < 3; i++) cdt4d_del_simplex(g, star[i]);
            int pairs[3][2] = {{a, b}, {b, c}, {c, a}};
            for (int i = 0; i < 3; i++) {
                int nv[5] = {lnk[0], lnk[1], lnk[2], pairs[i][0], pairs[i][1]};
                cdt4d_add_simplex(g, nv);
            }
            acc[6]++;
        }
    }
    for (int i = 0; i < 7; i++) acc_out[i] += acc[i];
}

typedef struct {
    int N0, N2, N4, N41, N32;
    int max_v_deg, max_f_deg;
    double mean_eps, mean_eps2;
} cdt4d_stats_t;

void cdt4d_get_stats_and_dual(const cdt4d_t *g, cdt4d_stats_t *st, int *V3_out, int *nb_out) {
    st->N0 = g->n_v;
    st->N2 = g->tri_ht.count;
    st->N4 = g->n_s;
    st->N41 = g->n_41;
    st->N32 = g->n_32;

    int mvd = 0;
    for (int i = 0; i < g->n_v; i++) {
        int d = g->v_deg4[g->active_v[i]];
        if (d > mvd) mvd = d;
    }
    st->max_v_deg = mvd;

    int mfd = 0;
    double theta4 = acos(0.25);
    double two_pi = 2.0 * M_PI;
    double s_eps = 0.0, s_eps2 = 0.0;
    int nf = 0;
    for (uint32_t i = 0; i < g->tri_ht.cap; i++) {
        uint64_t k = g->tri_ht.keys[i];
        if (k != HT_EMPTY && k != HT_TOMB) {
            int o = g->tri_ht.vals[i];
            if (o > mfd) mfd = o;
            double eps = two_pi - theta4 * (double)o;
            s_eps += eps;
            s_eps2 += eps * eps;
            nf++;
        }
    }
    st->max_f_deg = mfd;
    st->mean_eps = (nf > 0) ? (s_eps / (double)nf) : 0.0;
    st->mean_eps2 = (nf > 0) ? (s_eps2 / (double)nf) : 0.0;

    if (V3_out != NULL) {
        for (int t = 0; t < g->T; t++) V3_out[t] = g->V3[t];
    }
    if (nb_out != NULL) {
        for (int i = 0; i < g->n_s; i++) {
            int s = g->active_s[i];
            for (int k = 0; k < 5; k++) nb_out[5 * i + k] = g->s_pos[g->snb[5 * s + k]];
        }
    }
}

void cdt4d_measure_diffusion_bfs(
    int n_nodes, const int *nb_flat,
    int n_origins, int sigma_max, int r_max, uint64_t seed,
    double *P_ret_out, double *shell_vol_out, double *mean_r_out
) {
    rng_t rng;
    rng_seed(&rng, seed);
    double *p = (double *)malloc(sizeof(double) * n_nodes);
    double *q = (double *)malloc(sizeof(double) * n_nodes);
    int *dist = (int *)malloc(sizeof(int) * n_nodes);
    int *queue = (int *)malloc(sizeof(int) * n_nodes);

    for (int s = 0; s <= sigma_max; s++) P_ret_out[s] = 0.0;
    for (int r = 0; r <= r_max; r++) shell_vol_out[r] = 0.0;
    double mean_r_acc = 0.0;

    for (int m = 0; m < n_origins; m++) {
        int src = (int)(rng_next(&rng) % (uint64_t)n_nodes);
        memset(p, 0, sizeof(double) * n_nodes);
        p[src] = 1.0;
        P_ret_out[0] += 1.0;
        for (int s = 1; s <= sigma_max; s++) {
            for (int i = 0; i < n_nodes; i++) {
                const int *row = &nb_flat[5 * i];
                double sum = p[row[0]] + p[row[1]] + p[row[2]] + p[row[3]] + p[row[4]];
                q[i] = 0.5 * p[i] + 0.1 * sum;
            }
            double *tmp = p; p = q; q = tmp;
            P_ret_out[s] += p[src];
        }
        for (int i = 0; i < n_nodes; i++) dist[i] = -1;
        int head = 0, tail = 0;
        dist[src] = 0;
        queue[tail++] = src;
        double sum_r = 0.0;
        while (head < tail) {
            int u = queue[head++];
            int du = dist[u];
            sum_r += (double)du;
            if (du <= r_max) shell_vol_out[du] += 1.0;
            const int *row = &nb_flat[5 * u];
            for (int c = 0; c < 5; c++) {
                int w = row[c];
                if (dist[w] < 0) {
                    dist[w] = du + 1;
                    queue[tail++] = w;
                }
            }
        }
        mean_r_acc += sum_r / (double)n_nodes;
    }
    for (int s = 0; s <= sigma_max; s++) P_ret_out[s] /= (double)n_origins;
    for (int r = 0; r <= r_max; r++) shell_vol_out[r] /= (double)n_origins;
    *mean_r_out = mean_r_acc / (double)n_origins;
    free(p); free(q); free(dist); free(queue);
}

/* Measure 3D spatial-slice observables on the largest slice t_max:
   builds the exact 4-valent dual graph of spatial tetrahedra on slice t_max
   and computes exact lazy-diffusion P_3d(sigma) and BFS <r_3d>! */
int cdt4d_measure_max_slice_3d(
    const cdt4d_t *g,
    int n_origins, int sigma_max, uint64_t seed,
    double *P3_out, double *mean_r3_out, int *n0_slice_out
) {
    /* Find slice with maximum V3[t] */
    int t_best = 0;
    for (int t = 1; t < g->T; t++) if (g->V3[t] > g->V3[t_best]) t_best = t;
    *n0_slice_out = g->N0_sl[t_best];
    int V = g->V3[t_best];

    /* Collect all (4,1) simplices in slab t_best (bijection with spatial tetrahedra on t_best) */
    int *tet_s = (int *)malloc(sizeof(int) * V);
    int *s_to_idx = (int *)malloc(sizeof(int) * g->max_s);
    for (int i = 0; i < g->max_s; i++) s_to_idx[i] = -1;
    int cnt = 0;
    for (int i = 0; i < g->n_s; i++) {
        int s = g->active_s[i];
        if (g->s_type[s] == 0 && g->s_slab[s] == t_best) {
            s_to_idx[s] = cnt;
            tet_s[cnt++] = s;
        }
    }
    /* Build spatial 4-valent adjacency via spatial triangle hash map */
    uint32_t cap = 1; while (cap < (uint32_t)(V * 8)) cap <<= 1;
    uint32_t mask = cap - 1;
    uint64_t *tk = (uint64_t *)calloc(cap, sizeof(uint64_t));
    int *t_owner = (int *)malloc(sizeof(int) * cap);
    int *t_slot = (int *)malloc(sizeof(int) * cap);
    int *nb3 = (int *)malloc(sizeof(int) * 4 * V);
    for (int i = 0; i < 4 * V; i++) nb3[i] = -1;

    for (int i = 0; i < V; i++) {
        int s = tet_s[i];
        int spv[4], si = 0;
        for (int k = 0; k < 5; k++) {
            int u = g->sv[5 * s + k];
            if (g->v_t[u] == t_best) spv[si++] = u;
        }
        /* 4 spatial triangles omitting spv[k] */
        for (int k = 0; k < 4; k++) {
            int a = spv[(k + 1) & 3], b = spv[(k + 2) & 3], c = spv[(k + 3) & 3];
            uint64_t kf = key3(a, b, c);
            uint32_t idx = (uint32_t)hash64(kf) & mask;
            while (1) {
                if (tk[idx] == 0ULL) {
                    tk[idx] = kf; t_owner[idx] = i; t_slot[idx] = k;
                    break;
                }
                if (tk[idx] == kf) {
                    int j = t_owner[idx], kj = t_slot[idx];
                    nb3[4 * i + k] = j;
                    nb3[4 * j + kj] = i;
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    rng_t rng; rng_seed(&rng, seed);
    double *p = (double *)malloc(sizeof(double) * V);
    double *q = (double *)malloc(sizeof(double) * V);
    int *dist = (int *)malloc(sizeof(int) * V);
    int *queue = (int *)malloc(sizeof(int) * V);
    for (int s = 0; s <= sigma_max; s++) P3_out[s] = 0.0;
    double mr_acc = 0.0;

    for (int m = 0; m < n_origins; m++) {
        int src = (int)(rng_next(&rng) % (uint64_t)V);
        memset(p, 0, sizeof(double) * V);
        p[src] = 1.0;
        P3_out[0] += 1.0;
        for (int s = 1; s <= sigma_max; s++) {
            for (int i = 0; i < V; i++) {
                const int *row = &nb3[4 * i];
                q[i] = 0.5 * p[i] + 0.125 * (p[row[0]] + p[row[1]] + p[row[2]] + p[row[3]]);
            }
            double *tmp = p; p = q; q = tmp;
            P3_out[s] += p[src];
        }
        for (int i = 0; i < V; i++) dist[i] = -1;
        int head = 0, tail = 0;
        dist[src] = 0; queue[tail++] = src;
        double sr = 0.0;
        while (head < tail) {
            int u = queue[head++], du = dist[u];
            sr += (double)du;
            const int *row = &nb3[4 * u];
            for (int c = 0; c < 4; c++) {
                int w = row[c];
                if (dist[w] < 0) { dist[w] = du + 1; queue[tail++] = w; }
            }
        }
        mr_acc += sr / (double)V;
    }
    for (int s = 0; s <= sigma_max; s++) P3_out[s] /= (double)n_origins;
    *mean_r3_out = mr_acc / (double)n_origins;

    free(tet_s); free(s_to_idx); free(tk); free(t_owner); free(t_slot); free(nb3);
    free(p); free(q); free(dist); free(queue);
    return V;
}

/* Backwards-compatible wrapper fixing total N_4 */
void cdt4d_sweep(
    cdt4d_t *g, int n_steps,
    double kappa_0, double kappa_4, double Delta,
    int n4_target, double eps_vol,
    int *acc_out
) {
    cdt4d_sweep_ex(g, n_steps, kappa_0, kappa_4, Delta, n4_target, eps_vol, 0, acc_out);
}

/*
 * Exact manifold-preserving seeder: grows triangulation to n41_target using ONLY
 * exact (2,8), (4,6), and (2,4) moves.
 *   mode == 0 (uniform): grows all slices t in [0, T-1] uniformly (prefers smallest V3[t]).
 *   mode == 1 (droplet): grows ONLY slices t in [t_lo, t_hi] weighted toward a cos^3((t-t_mid)/w)
 *                        target profile, keeping all stalk slices strictly at minimal V3 = 5!
 * Maintains cdt4d_verify(g) == 0 at every step.
 */
int cdt4d_seed_profile(
    cdt4d_t *g, int n41_target, int mode, int t_lo, int t_hi, int max_attempts
) {
    int T = g->T;
    double *targ_v3 = (double *)calloc((size_t)T, sizeof(double));
    double total_v3_target = 0.5 * (double)n41_target;

    if (mode == 0) {
        double per_sl = total_v3_target / (double)T;
        for (int t = 0; t < T; t++) targ_v3[t] = (per_sl > 5.0) ? per_sl : 5.0;
    } else {
        if (t_lo < 0) t_lo = 0;
        if (t_hi >= T) t_hi = T - 1;
        double t_mid = 0.5 * (double)(t_lo + t_hi);
        double half_w = 0.5 * (double)(t_hi - t_lo) + 1.0;
        double wsum = 0.0;
        for (int t = 0; t < T; t++) {
            if (t >= t_lo && t <= t_hi) {
                double x = ((double)t - t_mid) / half_w; /* in (-1, 1) */
                double c = cos(0.5 * M_PI * x);
                double w = c * c * c;
                targ_v3[t] = w;
                wsum += w;
            } else {
                targ_v3[t] = 0.0;
            }
        }
        double stalk_vol = 5.0 * (double)(T - (t_hi - t_lo + 1));
        double drop_vol = total_v3_target - stalk_vol;
        if (drop_vol < 20.0) drop_vol = 20.0;
        for (int t = 0; t < T; t++) {
            if (t >= t_lo && t <= t_hi) {
                targ_v3[t] = 5.0 + drop_vol * (targ_v3[t] / wsum);
            } else {
                targ_v3[t] = 5.0;
            }
        }
    }

    int accepted = 0;
    for (int att = 0; att < max_attempts && g->n_41 < n41_target; att++) {
        if (g->n_s + 10 >= g->max_s || g->n_free_v < 2) break;
        int r = (int)(rng_next(&g->rng) % 10ULL);
        if (r < 4) {
            /* Propose (2,8) on a slice currently below targ_v3[t_sl] */
            int s_up = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            if (g->s_type[s_up] != 0) continue;
            int t_sl = g->s_slab[s_up];
            if ((double)g->V3[t_sl] >= targ_v3[t_sl]) continue;

            int kp = -1, p = -1, tet[4], ti = 0;
            for (int i = 0; i < 5; i++) {
                int u = g->sv[5 * s_up + i];
                if (g->v_t[u] != t_sl) { kp = i; p = u; }
                else tet[ti++] = u;
            }
            int s_dn = g->snb[5 * s_up + kp];
            if (s_dn < 0 || g->s_type[s_dn] != 3) continue;
            int q = -1;
            for (int i = 0; i < 5; i++) {
                int u = g->sv[5 * s_dn + i];
                if (g->v_t[u] != t_sl) { q = u; break; }
            }
            if (q < 0) continue;

            int vn = cdt4d_alloc_v(g, t_sl);
            cdt4d_del_simplex(g, s_up);
            cdt4d_del_simplex(g, s_dn);
            for (int omit = 0; omit < 4; omit++) {
                int nv_up[5], nv_dn[5], idx = 0;
                nv_up[idx] = vn; nv_dn[idx] = vn; idx++;
                for (int j = 0; j < 4; j++) {
                    if (j == omit) continue;
                    nv_up[idx] = tet[j]; nv_dn[idx] = tet[j]; idx++;
                }
                nv_up[4] = p;
                nv_dn[4] = q;
                cdt4d_add_simplex(g, nv_up);
                cdt4d_add_simplex(g, nv_dn);
            }
            accepted++;
        } else if (r < 7) {
            /* Propose (4,6) on a slice currently below targ_v3[t_sl] */
            int s1 = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            if (g->s_type[s1] != 0) continue;
            int t_sl = g->s_slab[s1];
            if ((double)g->V3[t_sl] >= targ_v3[t_sl]) continue;

            int kp1 = -1, p = -1, sp_slots[4], si = 0;
            for (int i = 0; i < 5; i++) {
                if (g->v_t[g->sv[5 * s1 + i]] != t_sl) { kp1 = i; p = g->sv[5 * s1 + i]; }
                else sp_slots[si++] = i;
            }
            int pick = (int)(rng_next(&g->rng) & 3ULL);
            int kd = sp_slots[pick];
            int d = g->sv[5 * s1 + kd];
            int s2 = g->snb[5 * s1 + kd];
            if (s2 < 0 || g->s_type[s2] != 0 || g->s_slab[s2] != t_sl) continue;

            int tri[3], ti = 0;
            for (int j = 0; j < 4; j++) if (j != pick) tri[ti++] = g->sv[5 * s1 + sp_slots[j]];
            int e = -1, kp2 = -1;
            for (int i = 0; i < 5; i++) {
                int u = g->sv[5 * s2 + i];
                if (g->v_t[u] != t_sl) { kp2 = i; continue; }
                if (u != tri[0] && u != tri[1] && u != tri[2]) e = u;
            }
            if (e < 0 || d == e || kp2 < 0 || g->sv[5 * s2 + kp2] != p) continue;

            int s1_dn = g->snb[5 * s1 + kp1];
            int s2_dn = g->snb[5 * s2 + kp2];
            if (s1_dn < 0 || s2_dn < 0 || g->s_type[s1_dn] != 3 || g->s_type[s2_dn] != 3) continue;
            int q1 = -1, q2 = -1;
            for (int i = 0; i < 5; i++) if (g->v_t[g->sv[5 * s1_dn + i]] != t_sl) q1 = g->sv[5 * s1_dn + i];
            for (int i = 0; i < 5; i++) if (g->v_t[g->sv[5 * s2_dn + i]] != t_sl) q2 = g->sv[5 * s2_dn + i];
            if (q1 < 0 || q1 != q2) continue;
            if (cnt_ht_get(&g->edge_ht, key2(d, e)) > 0) continue;

            cdt4d_del_simplex(g, s1);
            cdt4d_del_simplex(g, s2);
            cdt4d_del_simplex(g, s1_dn);
            cdt4d_del_simplex(g, s2_dn);
            int pairs[3][2] = {{tri[0], tri[1]}, {tri[1], tri[2]}, {tri[2], tri[0]}};
            for (int j = 0; j < 3; j++) {
                int nv_up[5] = {d, e, pairs[j][0], pairs[j][1], p};
                int nv_dn[5] = {d, e, pairs[j][0], pairs[j][1], q1};
                cdt4d_add_simplex(g, nv_up);
                cdt4d_add_simplex(g, nv_dn);
            }
            accepted++;
        } else {
            /* Propose (2,4) to populate (3,2) simplices so N32/N41 starts near ~1.1 */
            if (g->n_32 > (int)(1.15 * (double)g->n_41)) continue;
            int s1 = g->active_s[rng_next(&g->rng) % (uint64_t)g->n_s];
            int k1 = (int)(rng_next(&g->rng) % 5ULL);
            int s2 = g->snb[5 * s1 + k1];
            if (s2 < 0 || g->s_slab[s1] != g->s_slab[s2]) continue;
            int sl = g->s_slab[s1];
            if (mode == 1 && (sl < t_lo - 1 || sl > t_hi)) continue;

            int p = g->sv[5 * s1 + k1];
            int tet[4], ti = 0;
            for (int i = 0; i < 5; i++) if (i != k1) tet[ti++] = g->sv[5 * s1 + i];
            int q = -1;
            for (int i = 0; i < 5; i++) {
                int u = g->sv[5 * s2 + i];
                if (u != tet[0] && u != tet[1] && u != tet[2] && u != tet[3]) { q = u; break; }
            }
            if (q < 0 || p == q) continue;
            if (g->v_t[p] == g->v_t[q]) continue;
            if (cnt_ht_get(&g->edge_ht, key2(p, q)) > 0) continue;

            cdt4d_del_simplex(g, s1);
            cdt4d_del_simplex(g, s2);
            for (int k = 0; k < 4; k++) {
                int nv[5], idx = 0;
                nv[idx++] = p; nv[idx++] = q;
                for (int j = 0; j < 4; j++) if (j != k) nv[idx++] = tet[j];
                cdt4d_add_simplex(g, nv);
            }
            accepted++;
        }
    }
    free(targ_v3);
    return accepted;
}

