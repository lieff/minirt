/*
viewer.c — minimal interactive OBJ viewer for minirt.

Usage:
    ./viewer [file.obj]

If no OBJ is given, a small procedural scene (spheres + boxes on a ground
plane) is rendered instead.

Controls:
    W / S     forward / back
    A / D     strafe left / right
    Q / E     down / up
    mouse wheel  forward / back (3x faster)
    left mouse drag   look around
    right mouse drag  pan (up/down/left/right in the camera plane)
    Esc       quit

Build (requires GLFW + Vulkan loader):
    cc -O2 viewer.c -o viewer -I. $(pkg-config --cflags --libs glfw3) -lvulkan -lm
*/
#define MINIRT_IMPLEMENTATION
#include "minirt.h"

#include <GLFW/glfw3.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include "stb_image.h"

#define PI 3.14159265358979323846f

/* ---------------------------------------------------------------- math ---- */
typedef struct { float x, y, z; } vec3;

static vec3 v3(float x, float y, float z) { vec3 v; v.x = x; v.y = y; v.z = z; return v; }
static vec3 v3_add(vec3 a, vec3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static vec3 v3_sub(vec3 a, vec3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static vec3 v3_mul(vec3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static float v3_dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static vec3 v3_cross(vec3 a, vec3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static float v3_len(vec3 a) { return sqrtf(v3_dot(a, a)); }
static vec3 v3_norm(vec3 a) { float l = v3_len(a); return (l > 1e-8f) ? v3_mul(a, 1.0f / l) : v3(0, 0, 0); }

/* ---------------------------------------------------------------- mesh ---- */
typedef struct {
    float*    pos;     /* 3 floats per vertex */
    float*    uv;      /* 2 floats per vertex (may be NULL) */
    float*    nrm;     /* 3 floats per vertex (may be NULL) */
    uint32_t* idx;     /* 3 per triangle */
    uint32_t* tri_mat; /* 1 per triangle (local material index), may be NULL */
    int       pos_count, pos_cap;
    int       tri_count, tri_cap;
} mesh;

static void mesh_init(mesh* m) { memset(m, 0, sizeof(*m)); }

static void mesh_free(mesh* m)
{
    free(m->pos); free(m->uv); free(m->nrm); free(m->idx); free(m->tri_mat);
    m->pos = m->uv = m->nrm = NULL; m->idx = NULL; m->tri_mat = NULL;
    m->pos_count = m->pos_cap = 0;
    m->tri_count = m->tri_cap = 0;
}

static int mesh_add_pos(mesh* m, float x, float y, float z)
{
    if (m->pos_count == m->pos_cap) {
        int nc = m->pos_cap ? m->pos_cap * 2 : 4096;
        float* np = (float*)realloc(m->pos, (size_t)nc * 3 * sizeof(float));
        if (!np) return -1;
        m->pos = np; m->pos_cap = nc;
    }
    m->pos[m->pos_count * 3 + 0] = x;
    m->pos[m->pos_count * 3 + 1] = y;
    m->pos[m->pos_count * 3 + 2] = z;
    return m->pos_count++;
}

static void mesh_add_tri(mesh* m, uint32_t a, uint32_t b, uint32_t c)
{
    if (m->tri_count == m->tri_cap) {
        int nc = m->tri_cap ? m->tri_cap * 2 : 8192;
        uint32_t* ni = (uint32_t*)realloc(m->idx, (size_t)nc * 3 * sizeof(uint32_t));
        if (!ni) return;
        m->idx = ni; m->tri_cap = nc;
    }
    m->idx[m->tri_count * 3 + 0] = a;
    m->idx[m->tri_count * 3 + 1] = b;
    m->idx[m->tri_count * 3 + 2] = c;
    m->tri_count++;
}

/* Adds one full vertex (position + uv + normal). Used by the OBJ loader, which
   expands one vertex per face corner so each corner can carry its own uv/normal
   (the OBJ's shared v/vt/vn indices are resolved before this call). */
static int mesh_add_vertex(mesh* m, float px, float py, float pz,
                           float u, float v, float nx, float ny, float nz)
{
    if (m->pos_count == m->pos_cap) {
        int nc = m->pos_cap ? m->pos_cap * 2 : 65536;
        float* np = (float*)realloc(m->pos, (size_t)nc * 3 * sizeof(float));
        float* nu = (float*)realloc(m->uv,  (size_t)nc * 2 * sizeof(float));
        float* nn = (float*)realloc(m->nrm, (size_t)nc * 3 * sizeof(float));
        if (!np || !nu || !nn) return -1;
        m->pos = np; m->uv = nu; m->nrm = nn; m->pos_cap = nc;
    }
    m->pos[m->pos_count * 3 + 0] = px;
    m->pos[m->pos_count * 3 + 1] = py;
    m->pos[m->pos_count * 3 + 2] = pz;
    m->uv [m->pos_count * 2 + 0] = u;
    m->uv [m->pos_count * 2 + 1] = v;
    m->nrm[m->pos_count * 3 + 0] = nx;
    m->nrm[m->pos_count * 3 + 1] = ny;
    m->nrm[m->pos_count * 3 + 2] = nz;
    return m->pos_count++;
}

/* Like mesh_add_tri, but also records the triangle's (local) material index. */
static void mesh_add_tri_mat(mesh* m, uint32_t a, uint32_t b, uint32_t c, uint32_t mat)
{
    if (m->tri_count == m->tri_cap) {
        int nc = m->tri_cap ? m->tri_cap * 2 : 8192;
        uint32_t* ni = (uint32_t*)realloc(m->idx, (size_t)nc * 3 * sizeof(uint32_t));
        uint32_t* nm = (uint32_t*)realloc(m->tri_mat, (size_t)nc * sizeof(uint32_t));
        if (!ni || !nm) return;
        m->idx = ni; m->tri_mat = nm; m->tri_cap = nc;
    }
    m->idx[m->tri_count * 3 + 0] = a;
    m->idx[m->tri_count * 3 + 1] = b;
    m->idx[m->tri_count * 3 + 2] = c;
    m->tri_mat[m->tri_count] = mat;
    m->tri_count++;
}

/* Axis-aligned bounds of the mesh's positions. */
static void mesh_bounds(const mesh* m, vec3* lo, vec3* hi)
{
    lo->x = lo->y = lo->z = 1e30f;
    hi->x = hi->y = hi->z = -1e30f;
    for (int i = 0; i < m->pos_count; i++) {
        float x = m->pos[i * 3 + 0], y = m->pos[i * 3 + 1], z = m->pos[i * 3 + 2];
        if (x < lo->x) lo->x = x;
        if (y < lo->y) lo->y = y;
        if (z < lo->z) lo->z = z;
        if (x > hi->x) hi->x = x;
        if (y > hi->y) hi->y = y;
        if (z > hi->z) hi->z = z;
    }
}

/* Duplicates every triangle into its own three vertices (identity indices).
   The OBJ loader and the procedural scene share vertices between faces, which
   makes minirt's per-vertex flat-normal fallback average the face normals at
   shared corners (smooth shading). Splitting the vertices gives each triangle
   an independent flat normal, so boxes/spheres shade as flat surfaces. */
static void mesh_flatten(mesh* m)
{
    int nv = m->tri_count * 3;
    float* np = (float*)malloc((size_t)nv * 3 * sizeof(float));
    uint32_t* ni = (uint32_t*)malloc((size_t)nv * sizeof(uint32_t));
    if (!np || !ni) { free(np); free(ni); return; }
    for (int t = 0; t < m->tri_count; t++) {
        for (int k = 0; k < 3; k++) {
            uint32_t src = m->idx[t * 3 + k];
            np[(t * 3 + k) * 3 + 0] = m->pos[src * 3 + 0];
            np[(t * 3 + k) * 3 + 1] = m->pos[src * 3 + 1];
            np[(t * 3 + k) * 3 + 2] = m->pos[src * 3 + 2];
            ni[t * 3 + k] = (uint32_t)(t * 3 + k);
        }
    }
    free(m->pos); m->pos = np; m->pos_count = nv; m->pos_cap = nv;
    free(m->idx); m->idx = ni;
}

/* Recomputes the per-vertex normals with a crease angle, preserving smooth
   shading only across edges with a small dihedral angle.

   Many OBJ exporters (Blender's "smooth shading") share one averaged normal
   between faces that meet at a hard edge, so a wall corner shared with a
   perpendicular wall ends up lit as if the wall were chamfered at 45 degrees:
   the shading then slides across the whole wall instead of being constant.
   Here each corner's face normal is averaged only with neighbour faces whose
   normal is within `crease_deg`, which keeps flat surfaces flat while genuine
   round surfaces (columns, drapes) stay smooth. Corners are grouped by their
   position (the OBJ's "v" records are shared by the expanded per-corner
   vertices, so identical corners land in the same bucket). */
static unsigned crease_hash_pos(const float* p)
{
    uint32_t b[3];
    memcpy(&b[0], &p[0], 4);
    memcpy(&b[1], &p[1], 4);
    memcpy(&b[2], &p[2], 4);
    /* +0 and -0 compare equal but hash differently: canonicalize them. */
    for (int i = 0; i < 3; i++) if (b[i] == 0x80000000u) b[i] = 0u;
    unsigned h = (b[0] * 73856093u) ^ (b[1] * 19349663u) ^ (b[2] * 83492791u);
    return h ^ (h >> 15);
}

static void mesh_crease_normals(mesh* m, float crease_deg)
{
    const int nt = m->tri_count;
    if (nt <= 0 || !m->nrm) return;

    float* fn = (float*)malloc((size_t)nt * 3 * sizeof(float));
    if (!fn) return;
    for (int t = 0; t < nt; t++) {
        const uint32_t a = m->idx[t * 3 + 0], b = m->idx[t * 3 + 1], c = m->idx[t * 3 + 2];
        vec3 p0 = v3(m->pos[a * 3], m->pos[a * 3 + 1], m->pos[a * 3 + 2]);
        vec3 p1 = v3(m->pos[b * 3], m->pos[b * 3 + 1], m->pos[b * 3 + 2]);
        vec3 p2 = v3(m->pos[c * 3], m->pos[c * 3 + 1], m->pos[c * 3 + 2]);
        vec3 n = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));   /* area weighted */
        fn[t * 3 + 0] = n.x; fn[t * 3 + 1] = n.y; fn[t * 3 + 2] = n.z;
    }

    /* corner -> triangles sharing that position (open hashing, `next` chains).
       The table is sized from the mesh, not a fixed 1<<20 slots: a small OBJ
       does not need to clear 4 MB of buckets on every load. */
    const int nv = nt * 3;
    unsigned bits = 8;
    while ((1u << bits) < (unsigned)nv * 2u) bits++;
    const unsigned slots = 1u << bits;
    const unsigned mask = slots - 1u;
    int* head = (int*)malloc((size_t)slots * sizeof(int));
    int* next = (int*)malloc((size_t)nv * sizeof(int));
    if (!head || !next) { free(fn); free(head); free(next); return; }
    for (unsigned i = 0; i < slots; i++) head[i] = -1;
    for (int v = 0; v < nv; v++) {
        unsigned h = crease_hash_pos(&m->pos[v * 3]) & mask;
        next[v] = head[h];
        head[h] = v;
    }

    const float cos_crease = cosf(crease_deg * (PI / 180.0f));
    long changed = 0;
    for (int v = 0; v < nv; v++) {
        const int t = v / 3;
        float nx = fn[t * 3 + 0], ny = fn[t * 3 + 1], nz = fn[t * 3 + 2];
        float len = sqrtf(nx * nx + ny * ny + nz * nz);
        if (len < 1e-20f) continue;         /* degenerate: keep the OBJ normal */
        const float fx = nx / len, fy = ny / len, fz = nz / len;

        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        for (int w = head[crease_hash_pos(&m->pos[v * 3]) & mask]; w >= 0; w = next[w]) {
            if (m->pos[w * 3 + 0] != m->pos[v * 3 + 0] ||
                m->pos[w * 3 + 1] != m->pos[v * 3 + 1] ||
                m->pos[w * 3 + 2] != m->pos[v * 3 + 2]) continue;
            const int t2 = w / 3;
            const float ax = fn[t2 * 3 + 0], ay = fn[t2 * 3 + 1], az = fn[t2 * 3 + 2];
            const float l2 = sqrtf(ax * ax + ay * ay + az * az);
            if (l2 < 1e-20f) continue;
            if ((fx * ax + fy * ay + fz * az) / l2 < cos_crease) continue;   /* hard edge */
            sx += ax; sy += ay; sz += az;
        }

        float sl = sqrtf(sx * sx + sy * sy + sz * sz);
        if (sl < 1e-20f) { sx = fx; sy = fy; sz = fz; sl = 1.0f; }
        sx /= sl; sy /= sl; sz /= sl;
        /* `v` is a CORNER index; normals are indexed by POSITION. */
        const uint32_t p = m->idx[v];
        if (sx != m->nrm[p * 3 + 0] || sy != m->nrm[p * 3 + 1] || sz != m->nrm[p * 3 + 2]) changed++;
        m->nrm[p * 3 + 0] = sx; m->nrm[p * 3 + 1] = sy; m->nrm[p * 3 + 2] = sz;
    }

    free(fn); free(head); free(next);
    fprintf(stderr, "normals: crease %g deg, %ld/%d corners updated\n", crease_deg, changed, nv);
}

/* ---- normals: validation, then optional repair ----------------------------

   The shader orients a shading normal with the ray query's per-triangle
   front-face flag, i.e. it assumes every normal agrees with its triangle's
   winding. The loader below does NOT enforce that: it keeps whatever the file
   says, so a viewer can render the asset untouched. `mesh_check_normals()`
   reports violations, and `mesh_fix_normals()` repairs them. They are separate
   so the repair can be turned off from the command line. */

typedef struct {
    long bad_corners;       /* corner normals pointing against their winding */
    long bad_tris;          /* triangles with at least one such corner */
    long degenerate_tris;   /* zero-area triangles (no usable winding) */
    long unnormalized;      /* normals whose length is far from 1 */
    long zero_normals;      /* normals with (almost) no length at all */
    long opposing_shared;   /* corners pulled both ways by their neighbours */
} normal_report;

/* Per-corner dot(face, normal), cached so the checker and the repair agree.
   Returns NULL when the mesh has no normals. `out_tri` receives per-triangle
   degeneracy flags (may be NULL). */
static float* normal_corner_dots(const mesh* m, unsigned char* out_tri)
{
    if (!m->nrm || m->tri_count <= 0) return NULL;
    float* dots = (float*)malloc((size_t)m->tri_count * 3 * sizeof(float));
    if (!dots) return NULL;
    for (int t = 0; t < m->tri_count; t++) {
        const uint32_t i0 = m->idx[t * 3 + 0], i1 = m->idx[t * 3 + 1], i2 = m->idx[t * 3 + 2];
        vec3 p0 = v3(m->pos[i0 * 3], m->pos[i0 * 3 + 1], m->pos[i0 * 3 + 2]);
        vec3 p1 = v3(m->pos[i1 * 3], m->pos[i1 * 3 + 1], m->pos[i1 * 3 + 2]);
        vec3 p2 = v3(m->pos[i2 * 3], m->pos[i2 * 3 + 1], m->pos[i2 * 3 + 2]);
        vec3 face = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
        const int degenerate = (v3_dot(face, face) < 1e-20f);
        if (out_tri) out_tri[t] = (unsigned char)degenerate;
        for (int k = 0; k < 3; k++) {
            const uint32_t v = m->idx[t * 3 + k];
            dots[t * 3 + k] = degenerate ? 0.0f
                : v3_dot(face, v3(m->nrm[v * 3], m->nrm[v * 3 + 1], m->nrm[v * 3 + 2]));
        }
    }
    return dots;
}

/* Inspects the mesh against the requirements the shader relies on and fills
   `rep`. Returns 1 when everything is satisfied (the mesh can be rendered as
   is), 0 otherwise. Never modifies the mesh. */
static int mesh_check_normals(const mesh* m, normal_report* rep)
{
    memset(rep, 0, sizeof(*rep));
    if (!m->nrm || m->tri_count <= 0) return 1;

    unsigned char* degenerate = (unsigned char*)calloc((size_t)m->tri_count, 1);
    float* dots = normal_corner_dots(m, degenerate);
    if (!dots) { free(degenerate); return 1; }   /* cannot check: assume fine */

    for (int t = 0; t < m->tri_count; t++) {
        if (degenerate[t]) { rep->degenerate_tris++; continue; }
        int bad = 0;
        for (int k = 0; k < 3; k++) if (dots[t * 3 + k] < 0.0f) bad = 1;
        if (bad) { rep->bad_tris++; rep->bad_corners += 3; }
    }

    /* Normals that are not unit length (or are zero) break the shader's
       assumption that an interpolation stays a usable direction. */
    for (int v = 0; v < m->pos_count; v++) {
        vec3 n = v3(m->nrm[v * 3], m->nrm[v * 3 + 1], m->nrm[v * 3 + 2]);
        float len = v3_len(n);
        if (len < 1e-6f) rep->zero_normals++;
        else if (len < 0.99f || len > 1.01f) rep->unnormalized++;
    }
    /* Positions whose corners disagree about which side they are on: those
       cannot all be satisfied, so the repair has to pick a winner. One pass
       over the corners, flagging each sign per position. */
    const int nv = m->tri_count * 3;
    if (m->pos_count > 0) {
        unsigned char* seen_pos = (unsigned char*)calloc((size_t)m->pos_count, 1);
        unsigned char* seen_neg = (unsigned char*)calloc((size_t)m->pos_count, 1);
        if (seen_pos && seen_neg) {
            for (int v = 0; v < nv; v++) {
                const uint32_t p = m->idx[v];
                if (p >= (uint32_t)m->pos_count) continue;
                if (dots[v] < 0.0f) seen_neg[p] = 1; else seen_pos[p] = 1;
            }
            for (int p = 0; p < m->pos_count; p++)
                if (seen_neg[p] && seen_pos[p]) rep->opposing_shared++;
        }
        free(seen_pos); free(seen_neg);
    }

    free(dots); free(degenerate);
    return (rep->bad_corners == 0 && rep->zero_normals == 0);
}

/* Prints a human-readable summary of a normal_report. Returns 1 if anything
   was wrong, so callers can use it as `if (warn(...)) ...`. */
static int normal_report_warn(const normal_report* rep, const char* what)
{
    if (rep->bad_corners == 0 && rep->zero_normals == 0 &&
        rep->degenerate_tris == 0 && rep->unnormalized == 0) return 0;
    fprintf(stderr, "warning: %s: normals do not meet the renderer's requirements\n", what);
    if (rep->bad_corners)
        fprintf(stderr, "  %ld corner normals in %ld triangles point against their triangle's winding\n",
                rep->bad_corners, rep->bad_tris);
    if (rep->opposing_shared)
        fprintf(stderr, "  %ld corners are shared by triangles that disagree about the surface side\n",
                rep->opposing_shared);
    if (rep->zero_normals) fprintf(stderr, "  %ld zero-length normals\n", rep->zero_normals);
    if (rep->unnormalized) fprintf(stderr, "  %ld normals are not unit length\n", rep->unnormalized);
    if (rep->degenerate_tris) fprintf(stderr, "  %ld zero-area triangles (no usable winding)\n",
                                      rep->degenerate_tris);
    return 1;
}

/* Puts every normal on the same side as its triangle's winding.

   The repair is a single vote per corner POSITION, decided once from the
   normals as they were when the pass started, then applied in one sweep.
   Flipping per triangle (or re-reading the normals while still deciding)
   makes the pass order-dependent and non-idempotent: a triangle that disagrees
   with its neighbour undoes the neighbour's fix, so repeated runs oscillate.
   Corners whose neighbours cannot agree (a genuine winding seam) are left as
   authored; the caller has already been warned about them. */
static void mesh_fix_normals(mesh* m)
{
    if (!m->nrm || m->tri_count <= 0) return;

    /* Signs are captured BEFORE anything is modified, so the result depends
       only on the input mesh, never on the order of the writes below. */
    float* dots = normal_corner_dots(m, NULL);
    if (!dots) return;
    const int nv = m->tri_count * 3;

    unsigned bits = 8;
    while ((1u << bits) < (unsigned)m->pos_count * 2u) bits++;
    const unsigned slots = 1u << bits;
    const unsigned mask = slots - 1u;
    int* head = (int*)malloc((size_t)slots * sizeof(int));
    int* next = (int*)malloc((size_t)nv * sizeof(int));
    signed char* vote = (signed char*)calloc((size_t)nv, 1);
    if (!head || !next || !vote) { free(dots); free(head); free(next); free(vote); return; }
    for (unsigned i = 0; i < slots; i++) head[i] = -1;
    /* Group by POSITION index: the bucket is keyed by the vertex the corner
       references, so two corners of the same position always meet. */
    for (int v = 0; v < nv; v++) {
        const unsigned h = (m->idx[v] * 2654435761u >> 8) & mask;
        next[v] = head[h];
        head[h] = v;
    }

    /* Fill `vote` for the deciding corner of each position. Walk the corners
       in DESCENDING order: the deciding corner is the lowest index of its
       position, so by the time we reach it every sibling with a higher index
       has already copied its decision. */
    long flipped = 0, ambiguous = 0;
    for (int v = nv - 1; v >= 0; v--) {
        const unsigned h = (m->idx[v] * 2654435761u >> 8) & mask;
        int first = v;
        for (int w = head[h]; w >= 0; w = next[w]) {
            if (m->idx[w] != m->idx[v]) continue;
            if (w < first) first = w;
        }
        if (v != first) { vote[v] = vote[first]; continue; }

        float total = 0.0f, neg = 0.0f, pos = 0.0f;
        for (int w = head[h]; w >= 0; w = next[w]) {
            if (m->idx[w] != m->idx[v]) continue;
            const float d = fabsf(dots[w]);
            total += d;
            if (dots[w] < 0.0f) neg += d; else pos += d;
        }
        if (total <= 1e-20f) { vote[v] = 1; continue; }   /* unusable winding */
        if (neg <= pos) { vote[v] = 1; continue; }        /* already agrees */
        if (pos > 0.0f) { vote[v] = 1; ambiguous++; continue; }   /* seam */
        vote[v] = -1;
        flipped++;
    }

    long applied = 0;
    for (int v = 0; v < nv; v++) {
        if (vote[v] >= 0) continue;
        /* `v` is a CORNER index; normals are indexed by POSITION. The OBJ
           loader makes them equal (one vertex per corner) but other callers
           may not, so resolve through the index buffer. */
        const uint32_t p = m->idx[v];
        /* `0 - x` normalizes -0 to +0, so a flipped axis does not become -0. */
        m->nrm[p * 3 + 0] = 0.0f - m->nrm[p * 3 + 0];
        m->nrm[p * 3 + 1] = 0.0f - m->nrm[p * 3 + 1];
        m->nrm[p * 3 + 2] = 0.0f - m->nrm[p * 3 + 2];
        applied++;
    }

    free(dots); free(head); free(next); free(vote);
    if (applied) fprintf(stderr, "normals: flipped %ld corners to match their winding\n", applied);
    if (ambiguous) fprintf(stderr, "normals: left %ld seam corners untouched (neighbours disagree)\n", ambiguous);
}


/* --------------------------------------------------------- path helpers ---- */
static void path_dir(const char* path, char* out, size_t cap)
{
    const char* slash = strrchr(path, '/');
    if (!slash) { snprintf(out, cap, "./"); return; }
    size_t n = (size_t)(slash - path) + 1;
    if (n >= cap) n = cap - 1;
    memcpy(out, path, n);
    out[n] = '\0';
}

static void path_join(const char* dir, const char* name, char* out, size_t cap)
{
    snprintf(out, cap, "%s%s", dir, name);
}

/* ----------------------------------------------------- materials (MTL) ---- */
typedef struct {
    char  name[128];
    float kd[3];        /* diffuse color */
    float dissolve;     /* raw MTL "d" (1 = opaque) */
    char  map_kd[512];  /* resolved diffuse texture path (empty = none) */
    int   tex_slot;     /* resolved minirt texture slot, -1 = none */
} material;

typedef struct {
    material* items;
    int count, cap;
} material_lib;

static void material_lib_init(material_lib* lib) { memset(lib, 0, sizeof(*lib)); }

static void material_lib_free(material_lib* lib)
{
    free(lib->items);
    lib->items = NULL; lib->count = lib->cap = 0;
}

static material* material_lib_add(material_lib* lib, const char* name)
{
    if (lib->count == lib->cap) {
        int nc = lib->cap ? lib->cap * 2 : 64;
        material* ni = (material*)realloc(lib->items, (size_t)nc * sizeof(material));
        if (!ni) return NULL;
        lib->items = ni; lib->cap = nc;
    }
    material* mat = &lib->items[lib->count++];
    memset(mat, 0, sizeof(*mat));
    snprintf(mat->name, sizeof(mat->name), "%s", name);
    mat->kd[0] = 0.8f; mat->kd[1] = 0.8f; mat->kd[2] = 0.8f;  /* default gray */
    mat->dissolve = 1.0f;
    mat->tex_slot = -1;
    return mat;
}

static int material_lib_find(const material_lib* lib, const char* name)
{
    for (int i = 0; i < lib->count; i++)
        if (strcmp(lib->items[i].name, name) == 0) return i;
    return -1;
}

/* Parses a .mtl file, appending its materials to `lib`. Texture paths are
   resolved relative to `mtl_dir`. */
static int parse_mtl(const char* mtl_path, const char* mtl_dir, material_lib* lib)
{
    FILE* f = fopen(mtl_path, "rb");
    if (!f) return 0;

    char line[4096];
    material* cur = NULL;
    while (fgets(line, sizeof(line), f)) {
        char key[64];
        if (sscanf(line, "%63s", key) != 1) continue;
        if (strcmp(key, "newmtl") == 0) {
            char name[128];
            if (sscanf(line, "newmtl %127s", name) == 1)
                cur = material_lib_add(lib, name);
        } else if (cur && strcmp(key, "Kd") == 0) {
            sscanf(line, "Kd %f %f %f", &cur->kd[0], &cur->kd[1], &cur->kd[2]);
        } else if (cur && strcmp(key, "d") == 0) {
            float d = 1.0f;
            sscanf(line, "d %f", &d);
            cur->dissolve = d;
        } else if (cur && strcmp(key, "map_Kd") == 0) {
            char p[512];
            if (sscanf(line, "map_Kd %511s", p) == 1)
                path_join(mtl_dir, p, cur->map_kd, sizeof(cur->map_kd));
        }
    }
    fclose(f);
    return lib->count > 0;
}

/* ------------------------------------------------------------- OBJ load ---- */
/* Loads positions ("v"), texcoords ("vt"), normals ("vn") and faces ("f"),
   expanding one vertex per face corner so each corner keeps its own uv/normal.
   Materials come from the OBJ's "mtllib" MTL file (Kd + map_Kd + d). `lib`
   receives the materials in local-index order (matching tri_mat). Returns 1 on
   success. */
static int load_obj(mesh* m, const char* path, material_lib* lib)
{
    FILE* f = fopen(path, "rb");
    if (!f) return 0;

    char line[8192];
    char obj_dir[512];
    path_dir(path, obj_dir, sizeof(obj_dir));

    /* Pass 1: find the MTL file (it precedes the faces). */
    char mtl_path[512] = {0};
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "mtllib", 6) == 0) {
            char name[512];
            if (sscanf(line, "mtllib %511s", name) == 1) {
                path_join(obj_dir, name, mtl_path, sizeof(mtl_path));
                break;
            }
        }
        if (line[0] == 'f' && line[1] == ' ') break;
    }
    rewind(f);

    if (mtl_path[0]) {
        char mtl_dir[512];
        path_dir(mtl_path, mtl_dir, sizeof(mtl_dir));
        parse_mtl(mtl_path, mtl_dir, lib);
    }
    if (lib->count == 0)   /* ensure a default material (index 0) */
        material_lib_add(lib, "default");

    /* Temp arrays for the OBJ's shared v/vt/vn. */
    float* v  = NULL; int nv = 0, cv = 0;
    float* vt = NULL; int nt = 0, ct = 0;
    float* vn = NULL; int nn = 0, cn = 0;

    int cur_mat = 0;

    while (fgets(line, sizeof(line), f)) {
        if (line[0] == 'v' && line[1] == ' ') {
            float x, y, z;
            if (sscanf(line, "v %f %f %f", &x, &y, &z) == 3) {
                if (nv == cv) {
                    cv = cv ? cv * 2 : 65536;
                    float* t = (float*)realloc(v, (size_t)cv * 3 * sizeof(float));
                    if (!t) break;
                    v = t;
                }
                v[nv*3+0]=x; v[nv*3+1]=y; v[nv*3+2]=z; nv++;
            }
        } else if (line[0] == 'v' && line[1] == 't') {
            float u, vv;
            if (sscanf(line, "vt %f %f", &u, &vv) == 2) {
                if (nt == ct) {
                    ct = ct ? ct * 2 : 65536;
                    float* t = (float*)realloc(vt, (size_t)ct * 2 * sizeof(float));
                    if (!t) break;
                    vt = t;
                }
                vt[nt*2+0]=u; vt[nt*2+1]=vv; nt++;
            }
        } else if (line[0] == 'v' && line[1] == 'n') {
            float x, y, z;
            if (sscanf(line, "vn %f %f %f", &x, &y, &z) == 3) {
                if (nn == cn) {
                    cn = cn ? cn * 2 : 65536;
                    float* t = (float*)realloc(vn, (size_t)cn * 3 * sizeof(float));
                    if (!t) break;
                    vn = t;
                }
                vn[nn*3+0]=x; vn[nn*3+1]=y; vn[nn*3+2]=z; nn++;
            }
        } else if (strncmp(line, "usemtl", 6) == 0) {
            char name[128];
            if (sscanf(line, "usemtl %127s", name) == 1) {
                int idx = material_lib_find(lib, name);
                if (idx < 0) {
                    material_lib_add(lib, name);
                    idx = lib->count - 1;
                }
                cur_mat = idx;
            }
        } else if (line[0] == 'f' && line[1] == ' ') {
            int cvi[32], cvt[32], cvn[32];
            int nc = 0;
            char* p = line + 2;
            while (*p) {
                while (*p == ' ') p++;
                if (!*p || *p == '\n' || *p == '\r') break;
                int vi = (int)strtol(p, &p, 10);
                int ti = -1, ni = -1;
                if (*p == '/') {
                    p++;
                    if (*p != '/') ti = (int)strtol(p, &p, 10);
                    if (*p == '/') {
                        p++;
                        if (*p && *p != ' ' && *p != '\n' && *p != '\r') ni = (int)strtol(p, &p, 10);
                    }
                }
                while (*p && *p != ' ') p++;
                cvi[nc] = vi; cvt[nc] = ti; cvn[nc] = ni; nc++;
                if (nc >= 32) break;
            }
            for (int i = 1; i + 1 < nc; i++) {   /* fan triangulate */
                int c[3] = {0, i, i + 1};
                uint32_t t[3];
                for (int k = 0; k < 3; k++) {
                    int vi = cvi[c[k]], ti = cvt[c[k]], ni = cvn[c[k]];
                    float px=0, py=0, pz=0, u=0, vv=0, nx=0, ny=1, nz=0;
                    if (vi < 0) vi = nv + vi + 1; else vi = vi - 1;
                    if (vi >= 0 && vi < nv) { px=v[vi*3+0]; py=v[vi*3+1]; pz=v[vi*3+2]; }
                    if (ti < 0) ti = nt + ti + 1; else ti = ti - 1;
                    if (ti >= 0 && ti < nt) { u=vt[ti*2+0]; vv=vt[ti*2+1]; }
                    if (ni < 0) ni = nn + ni + 1; else ni = ni - 1;
                    if (ni >= 0 && ni < nn) { nx=vn[ni*3+0]; ny=vn[ni*3+1]; nz=vn[ni*3+2]; }
                    t[k] = (uint32_t)mesh_add_vertex(m, px, py, pz, u, vv, nx, ny, nz);
                }
                mesh_add_tri_mat(m, t[0], t[1], t[2], (uint32_t)cur_mat);
            }
        }
    }
    fclose(f);
    free(v); free(vt); free(vn);

    /* The loader stops here: the mesh is exactly what the file described. The
       normal cleanup lives in obj_prepare_normals() so it can be skipped. */
    return m->tri_count > 0;
}

/* ---------------------------------------------------- normals postprocess --- */
/* Options for the optional normal cleanup that runs after loading. */
typedef struct {
    int   check;        /* report violations of the renderer's requirements */
    int   crease;       /* 1 = recompute normals with `crease_deg` */
    float crease_deg;
    int   orient;       /* 1 = put normals on the winding's side */
} obj_fixup;

static void obj_fixup_default(obj_fixup* f)
{
    f->check = 1;
    f->crease = 1;
    f->crease_deg = 30.0f;
    f->orient = 1;
}

/* Applies the requested normal cleanup to a freshly loaded mesh.

   Deliberately separate from load_obj(): `obj_fixup.none` (all zeros) leaves
   the asset exactly as authored, which is what you want when comparing against
   the source or debugging an exporter. The steps run in this order and each one
   is optional:
     1. check  - report what does not satisfy the shader's assumptions;
     2. crease - recompute normals so hard edges stay hard;
     3. orient - put normals on their triangle's winding side;
     4. check  - report again, so remaining violations are visible.
   The crease step already produces winding-consistent normals, so `orient` is
   a no-op after it; it is still needed when only `orient` is enabled. */
static void obj_prepare_normals(mesh* m, const obj_fixup* f, const char* what)
{
    if (!m->nrm || m->tri_count <= 0) return;

    normal_report rep;
    if (f->check) {
        mesh_check_normals(m, &rep);
        normal_report_warn(&rep, what);
    }

    if (f->crease && f->crease_deg >= 1.0f) mesh_crease_normals(m, f->crease_deg);
    if (f->orient) mesh_fix_normals(m);

    if (f->check) {
        mesh_check_normals(m, &rep);
        if (normal_report_warn(&rep, what))
            fprintf(stderr, "  (rerun with --no-fixup to see the unmodified import)\n");
    }
}

/* Loads each material's diffuse texture into minirt and resolves its slot. */
static void load_textures(MiniRT* rt, material_lib* lib)
{
    stbi_set_flip_vertically_on_load(1);   /* match the saba renderer */
    for (int i = 0; i < lib->count; i++) {
        material* mat = &lib->items[i];
        if (mat->map_kd[0] == '\0') { mat->tex_slot = -1; continue; }
        for (int j = 0; j < i; j++) {   /* dedup by path */
            if (lib->items[j].map_kd[0] &&
                strcmp(lib->items[j].map_kd, mat->map_kd) == 0 &&
                lib->items[j].tex_slot >= 0) {
                mat->tex_slot = lib->items[j].tex_slot;
                break;
            }
        }
        if (mat->tex_slot >= 0) continue;
        int w = 0, h = 0, comp = 0;
        uint8_t* px = stbi_load(mat->map_kd, &w, &h, &comp, 4);
        if (!px) {
            fprintf(stderr, "texture load failed: %s (%s)\n", mat->map_kd, stbi_failure_reason());
            mat->tex_slot = -1;
            continue;
        }
        minirt_texture* tex = minirt_add_texture(rt, px, w, h);
        stbi_image_free(px);
        mat->tex_slot = tex ? minirt_texture_index(rt, tex) : -1;
    }
}

/* Builds the minirt material array (one per material_lib entry). */
static void build_materials(const material_lib* lib, minirt_material** out, int* out_count)
{
    *out = NULL; *out_count = 0;
    if (lib->count <= 0) return;
    minirt_material* mats = (minirt_material*)calloc((size_t)lib->count, sizeof(minirt_material));
    if (!mats) return;
    for (int i = 0; i < lib->count; i++) {
        const material* m = &lib->items[i];
        mats[i].diffuse_color1[0] = m->kd[0];
        mats[i].diffuse_color1[1] = m->kd[1];
        mats[i].diffuse_color1[2] = m->kd[2];
        /* Blender MTL quirk: "d 0.0" means opaque (not transparent). */
        mats[i].diffuse_color1[3] = (m->dissolve == 0.0f) ? 1.0f : m->dissolve;
        if (m->tex_slot >= 0) {
            mats[i].diffuse_tex1[0] = m->tex_slot;
            mats[i].diffuse_tex1[3] = 1;  /* opaque texture */
        }
    }
    *out = mats;
    *out_count = lib->count;
}

/* ---------------------------------------------------- procedural scene ---- */
/* Single-pole UV sphere (no degenerate triangles). */
static void scene_add_sphere(mesh* m, vec3 c, float r, int slices, int stacks)
{
    if (slices < 3) slices = 3;
    if (stacks < 2) stacks = 2;

    mesh_add_pos(m, c.x, c.y + r, c.z);                     /* top pole */
    for (int i = 1; i <= stacks - 1; i++) {
        float theta = PI * (float)i / (float)stacks;
        for (int j = 0; j < slices; j++) {
            float phi = 2.0f * PI * (float)j / (float)slices;
            mesh_add_pos(m,
                c.x + r * sinf(theta) * cosf(phi),
                c.y + r * cosf(theta),
                c.z + r * sinf(theta) * sinf(phi));
        }
    }
    mesh_add_pos(m, c.x, c.y - r, c.z);                     /* bottom pole */

    /* index helper: ring i (0 = top pole, stacks = bottom pole), slice j */
    #define VIDX(i, j) ((i) == 0 ? 0 : (i) == (stacks) ? (1 + (stacks - 1) * (slices)) : (1 + (i - 1) * (slices) + (j)))

    for (int j = 0; j < slices; j++) {
        int j1 = (j + 1) % slices;
        mesh_add_tri(m, (uint32_t)VIDX(0, 0), (uint32_t)VIDX(1, j1), (uint32_t)VIDX(1, j));  /* top cap */
    }
    for (int i = 1; i <= stacks - 2; i++) {
        for (int j = 0; j < slices; j++) {
            int j1 = (j + 1) % slices;
            int a = VIDX(i, j), b = VIDX(i, j1), c = VIDX(i + 1, j), d = VIDX(i + 1, j1);
            mesh_add_tri(m, (uint32_t)a, (uint32_t)b, (uint32_t)c);
            mesh_add_tri(m, (uint32_t)b, (uint32_t)d, (uint32_t)c);
        }
    }
    for (int j = 0; j < slices; j++) {
        int j1 = (j + 1) % slices;
        mesh_add_tri(m, (uint32_t)VIDX(stacks - 1, j), (uint32_t)VIDX(stacks - 1, j1), (uint32_t)VIDX(stacks, 0));  /* bottom cap */
    }
    #undef VIDX
}

static void scene_add_box(mesh* m, vec3 lo, vec3 hi)
{
    int v[8];
    v[0] = mesh_add_pos(m, lo.x, lo.y, lo.z);
    v[1] = mesh_add_pos(m, hi.x, lo.y, lo.z);
    v[2] = mesh_add_pos(m, hi.x, hi.y, lo.z);
    v[3] = mesh_add_pos(m, lo.x, hi.y, lo.z);
    v[4] = mesh_add_pos(m, lo.x, lo.y, hi.z);
    v[5] = mesh_add_pos(m, hi.x, lo.y, hi.z);
    v[6] = mesh_add_pos(m, hi.x, hi.y, hi.z);
    v[7] = mesh_add_pos(m, lo.x, hi.y, hi.z);

    static const int faces[12][3] = {
        {0,2,1},{0,3,2},   /* -z */
        {4,5,6},{4,6,7},   /* +z */
        {0,5,4},{0,1,5},   /* -y */
        {3,6,2},{3,7,6},   /* +y */
        {0,7,3},{0,4,7},   /* -x */
        {1,6,5},{1,2,6},   /* +x */
    };
    for (int i = 0; i < 12; i++)
        mesh_add_tri(m, (uint32_t)v[faces[i][0]], (uint32_t)v[faces[i][1]], (uint32_t)v[faces[i][2]]);
}

static void scene_generate(mesh* m)
{
    /* ground plane (Y = 0) — wound CCW from above so the flat normal is +Y */
    float s = 20.0f;
    int g0 = mesh_add_pos(m, -s, 0, -s);
    int g1 = mesh_add_pos(m,  s, 0, -s);
    int g2 = mesh_add_pos(m,  s, 0,  s);
    int g3 = mesh_add_pos(m, -s, 0,  s);
    mesh_add_tri(m, (uint32_t)g0, (uint32_t)g2, (uint32_t)g1);
    mesh_add_tri(m, (uint32_t)g0, (uint32_t)g3, (uint32_t)g2);

    scene_add_sphere(m, v3(-2.0f, 1.0f, -1.0f), 1.0f, 32, 20);
    scene_add_sphere(m, v3( 0.0f, 0.6f,  1.0f), 0.6f, 32, 20);
    scene_add_sphere(m, v3( 2.0f, 1.4f,  0.0f), 1.4f, 32, 20);

    scene_add_box(m, v3(-1.5f, 0.0f, -2.5f), v3(-0.5f, 1.5f, -1.5f));
    scene_add_box(m, v3( 0.5f, 0.0f, -2.5f), v3( 1.5f, 1.0f, -1.5f));
}

/* --------------------------------------------------------------- camera ---- */
typedef struct {
    vec3  eye;
    float yaw, pitch;
    float move_speed;   /* units/second, scaled to the scene size */
} camera;

static void cam_basis(const camera* c, vec3* fwd, vec3* right, vec3* cam_up)
{
    fwd->x = cosf(c->pitch) * sinf(c->yaw);
    fwd->y = sinf(c->pitch);
    fwd->z = cosf(c->pitch) * cosf(c->yaw);
    *right = v3_norm(v3_cross(*fwd, v3(0, 1, 0)));
    *cam_up = v3_norm(v3_cross(*right, *fwd));
}

/* Scroll-wheel delta, accumulated by the GLFW scroll callback and consumed once
   per frame in cam_update(). yoffset > 0 = wheel up (move forward). */
static double g_scroll_y = 0.0;

static void scroll_cb(GLFWwindow* win, double xoffset, double yoffset)
{
    (void)win;
    (void)xoffset;
    g_scroll_y += yoffset;
}

static void cam_update(camera* c, GLFWwindow* win, float dt)
{
    const float speed = c->move_speed * dt;
    const vec3  up = v3(0, 1, 0);
    vec3 fwd, right, cam_up;
    cam_basis(c, &fwd, &right, &cam_up);

    if (glfwGetKey(win, GLFW_KEY_W) == GLFW_PRESS) c->eye = v3_add(c->eye, v3_mul(fwd, speed));
    if (glfwGetKey(win, GLFW_KEY_S) == GLFW_PRESS) c->eye = v3_sub(c->eye, v3_mul(fwd, speed));
    if (glfwGetKey(win, GLFW_KEY_D) == GLFW_PRESS) c->eye = v3_add(c->eye, v3_mul(right, speed));
    if (glfwGetKey(win, GLFW_KEY_A) == GLFW_PRESS) c->eye = v3_sub(c->eye, v3_mul(right, speed));
    if (glfwGetKey(win, GLFW_KEY_E) == GLFW_PRESS) c->eye = v3_add(c->eye, v3_mul(up, speed));
    if (glfwGetKey(win, GLFW_KEY_Q) == GLFW_PRESS) c->eye = v3_sub(c->eye, v3_mul(up, speed));

    /* Scroll wheel: move forward/backward at 3x the WASD speed. */
    if (g_scroll_y != 0.0) {
        c->eye = v3_add(c->eye, v3_mul(fwd, (float)(g_scroll_y * 3.0 * speed)));
        g_scroll_y = 0.0;
    }

    /* Left mouse: drag to look around (yaw/pitch). */
    static double look_x = -1, look_y = -1;
    if (glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
        double mx, my;
        glfwGetCursorPos(win, &mx, &my);
        if (look_x >= 0) {
            c->yaw   -= (float)((mx - look_x) * 0.003);
            c->pitch -= (float)((my - look_y) * 0.003);  /* screen Y grows downward */
            if (c->pitch >  1.55f) c->pitch =  1.55f;
            if (c->pitch < -1.55f) c->pitch = -1.55f;
        }
        look_x = mx; look_y = my;
    } else {
        look_x = look_y = -1;
    }

    /* Right mouse: pan in the camera plane (grab-style: camera follows the
       mouse). This moves up/down/left/right, since WASD is forward/strafe. */
    static double pan_x = -1, pan_y = -1;
    if (glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
        double mx, my;
        glfwGetCursorPos(win, &mx, &my);
        if (pan_x >= 0) {
            float pan_scale = c->move_speed * 0.00125f;  /* ~0.005 at the old 4 u/s */
            double dx = (mx - pan_x) * pan_scale;
            double dy = (my - pan_y) * pan_scale;
            c->eye = v3_add(c->eye, v3_mul(right, (float)dx));   /* drag right -> move right */
            c->eye = v3_sub(c->eye, v3_mul(cam_up, (float)dy));  /* drag down  -> move down */
        }
        pan_x = mx; pan_y = my;
    } else {
        pan_x = pan_y = -1;
    }
}

/* ------------------------------------------------------------- swapchain ---- */
typedef struct {
    VkSwapchainKHR swapchain;
    uint32_t       width, height, count;
    VkImage*       images;
    VkSemaphore*   render_done;   /* one per swapchain image */
} swapchain;

static int swapchain_create(MiniRT* rt, VkSurfaceKHR surface, swapchain* sc, int fbw, int fbh)
{
    VkPhysicalDevice gpu = minirt_get_physical_device(rt);
    VkDevice         dev = minirt_get_device(rt);

    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, surface, &caps);

    uint32_t fc = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &fc, NULL);
    VkSurfaceFormatKHR* formats = (VkSurfaceFormatKHR*)malloc(fc * sizeof(VkSurfaceFormatKHR));
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &fc, formats);
    VkSurfaceFormatKHR fmt = formats[0];
    for (uint32_t i = 0; i < fc; i++) {
        if (formats[i].format == VK_FORMAT_R8G8B8A8_UNORM &&
            formats[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { fmt = formats[i]; break; }
    }
    free(formats);

    uint32_t mc = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(gpu, surface, &mc, NULL);
    VkPresentModeKHR* modes = (VkPresentModeKHR*)malloc(mc * sizeof(VkPresentModeKHR));
    vkGetPhysicalDeviceSurfacePresentModesKHR(gpu, surface, &mc, modes);
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    for (uint32_t i = 0; i < mc; i++) {
        if (modes[i] == VK_PRESENT_MODE_MAILBOX_KHR) { mode = modes[i]; break; }
    }
    free(modes);

    VkExtent2D extent = caps.currentExtent;
    if (extent.width == 0xFFFFFFFFu) {          /* currentExtent undefined: use framebuffer */
        extent.width  = (uint32_t)(fbw > 0 ? fbw : 1280);
        extent.height = (uint32_t)(fbh > 0 ? fbh : 800);
    }
    if (extent.width  < caps.minImageExtent.width)  extent.width  = caps.minImageExtent.width;
    if (extent.height < caps.minImageExtent.height) extent.height = caps.minImageExtent.height;
    if (caps.maxImageExtent.width  && extent.width  > caps.maxImageExtent.width)  extent.width  = caps.maxImageExtent.width;
    if (caps.maxImageExtent.height && extent.height > caps.maxImageExtent.height) extent.height = caps.maxImageExtent.height;

    uint32_t count = caps.minImageCount + 1;
    if (caps.maxImageCount && count > caps.maxImageCount) count = caps.maxImageCount;

    VkSwapchainCreateInfoKHR sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = surface;
    sci.minImageCount = count;
    sci.imageFormat = fmt.format;
    sci.imageColorSpace = fmt.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = mode;
    sci.clipped = VK_TRUE;

    if (vkCreateSwapchainKHR(dev, &sci, NULL, &sc->swapchain) != VK_SUCCESS)
        return 0;

    vkGetSwapchainImagesKHR(dev, sc->swapchain, &sc->count, NULL);
    sc->images = (VkImage*)malloc(sc->count * sizeof(VkImage));
    vkGetSwapchainImagesKHR(dev, sc->swapchain, &sc->count, sc->images);

    VkSemaphoreCreateInfo sem;
    memset(&sem, 0, sizeof(sem));
    sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sc->render_done = (VkSemaphore*)malloc(sc->count * sizeof(VkSemaphore));
    for (uint32_t i = 0; i < sc->count; i++)
        vkCreateSemaphore(dev, &sem, NULL, &sc->render_done[i]);

    sc->width = extent.width;
    sc->height = extent.height;
    return 1;
}

static void swapchain_destroy(MiniRT* rt, swapchain* sc)
{
    VkDevice dev = minirt_get_device(rt);
    if (sc->render_done) {
        for (uint32_t i = 0; i < sc->count; i++) vkDestroySemaphore(dev, sc->render_done[i], NULL);
        free(sc->render_done);
        sc->render_done = NULL;
    }
    if (sc->swapchain) vkDestroySwapchainKHR(dev, sc->swapchain, NULL);
    free(sc->images);
    memset(sc, 0, sizeof(*sc));
}

/* ----------------------------------- overlay: GENERAL -> PRESENT_SRC_KHR ---- */
typedef struct { VkImage image; } overlay_ctx;

static void overlay_to_present(void* ud, VkCommandBuffer cmd, uint32_t image_index)
{
    (void)image_index;
    overlay_ctx* c = (overlay_ctx*)ud;
    VkImageSubresourceRange sr;
    memset(&sr, 0, sizeof(sr));
    sr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    sr.levelCount = 1; sr.layerCount = 1;
    VkImageMemoryBarrier b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    b.image = c->image;
    b.subresourceRange = sr;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                         0, NULL, 0, NULL, 1, &b);
}

/* ------------------------------------------------------------------- main -- */
static void usage(const char* argv0)
{
    fprintf(stderr,
        "usage: %s [options] [model.obj]\n"
        "\n"
        "Normal post-processing (applies to OBJ imports):\n"
        "  --no-fixup          load the file as-is, no normals cleanup at all\n"
        "  --no-crease         keep the file's normals (skip the crease recompute)\n"
        "  --crease <deg>      crease angle for the recompute (default 30)\n"
        "  --no-orient         do not flip normals onto their winding's side\n"
        "  --no-check          do not report normals that break the requirements\n"
        "\n"
        "Without a model, the built-in test scene is shown.\n",
        argv0);
}

int main(int argc, char** argv)
{
    if (!glfwInit()) { fprintf(stderr, "glfwInit failed\n"); return 1; }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* win = glfwCreateWindow(1280, 800, "minirt viewer", NULL, NULL);
    if (!win) { fprintf(stderr, "window creation failed\n"); glfwTerminate(); return 1; }

    uint32_t ext_count = 0;
    const char** exts = glfwGetRequiredInstanceExtensions(&ext_count);
    MiniRT* rt = minirt_create_with_extensions(ext_count, exts);
    if (!rt) { fprintf(stderr, "minirt_create failed (no ray tracing device?)\n"); glfwDestroyWindow(win); glfwTerminate(); return 1; }

    /* --- command line --- */
    obj_fixup fixup;
    obj_fixup_default(&fixup);
    const char* obj_path = NULL;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (strcmp(a, "--no-fixup") == 0) {
            fixup.check = fixup.crease = fixup.orient = 0;
        } else if (strcmp(a, "--no-crease") == 0) {
            fixup.crease = 0;
        } else if (strcmp(a, "--no-orient") == 0) {
            fixup.orient = 0;
        } else if (strcmp(a, "--no-check") == 0) {
            fixup.check = 0;
        } else if (strcmp(a, "--crease") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--crease needs a value\n"); usage(argv[0]); return 1; }
            fixup.crease_deg = (float)atof(argv[++i]);
            fixup.crease = (fixup.crease_deg >= 1.0f);
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (a[0] == '-') {
            fprintf(stderr, "unknown option: %s\n", a);
            usage(argv[0]);
            return 1;
        } else if (!obj_path) {
            obj_path = a;
        } else {
            fprintf(stderr, "only one model can be opened at a time\n");
            return 1;
        }
    }
    /* Keep the long-standing env override working alongside the flags. */
    if (getenv("OBJ_CREASE")) {
        fixup.crease_deg = (float)atof(getenv("OBJ_CREASE"));
        fixup.crease = (fixup.crease_deg >= 1.0f);
    }

    /* --- scene --- */
    mesh m; mesh_init(&m);
    material_lib mtls; material_lib_init(&mtls);
    int is_obj = 0;
    if (obj_path) {
        is_obj = load_obj(&m, obj_path, &mtls);
        if (!is_obj) {
            fprintf(stderr, "failed to load %s; using default scene\n", obj_path);
            scene_generate(&m);
        } else {
            obj_prepare_normals(&m, &fixup, obj_path);
        }
    } else {
        scene_generate(&m);
    }
    printf("scene: %d triangles, %d materials\n", m.tri_count, mtls.count);

    if (is_obj) {
        /* OBJ geometry is already expanded per corner (uv/normal per vertex). */
        load_textures(rt, &mtls);
    } else {
        /* Split shared vertices so minirt's flat-normal fallback shades each
           triangle independently (otherwise shared box corners average face
           normals). */
        mesh_flatten(&m);
    }

    minirt_model* model = minirt_add_model_ex(rt, "scene", m.pos, m.uv, m.nrm,
                                              m.pos_count, m.idx, m.tri_mat, m.tri_count);
    if (!model) { fprintf(stderr, "minirt_add_model failed\n"); minirt_destroy(rt); material_lib_free(&mtls); mesh_free(&m); glfwDestroyWindow(win); glfwTerminate(); return 1; }

    if (is_obj && mtls.count > 0) {
        minirt_material* mats = NULL; int mat_count = 0;
        build_materials(&mtls, &mats, &mat_count);
        if (mats && mat_count > 0) {
            minirt_set_model_materials(rt, model, mats, 0, mat_count);
            free(mats);
        }
    }
    material_lib_free(&mtls);

    minirt_mat4 ident = minirt_mat4_identity();
    minirt_instance* inst = minirt_add_instance(rt, model, &ident);
    if (!inst) { fprintf(stderr, "minirt_add_instance failed\n"); minirt_destroy(rt); mesh_free(&m); glfwDestroyWindow(win); glfwTerminate(); return 1; }

    /* --- surface + swapchain --- */
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    glfwCreateWindowSurface(minirt_get_instance(rt), win, NULL, &surface);
    swapchain sc; memset(&sc, 0, sizeof(sc));

    /* --- camera --- */
    camera cam;
    {
        vec3 lo, hi;
        mesh_bounds(&m, &lo, &hi);
        vec3 center = v3_mul(v3_add(lo, hi), 0.5f);
        float radius = v3_len(v3_sub(hi, lo)) * 0.5f;
        if (radius < 1e-3f) radius = 1.0f;
        cam.eye = v3_add(center, v3(0.0f, radius * 0.4f, radius * 1.8f));
        cam.yaw = PI;        /* look toward -Z (at the scene) */
        cam.pitch = -0.15f;
        cam.move_speed = radius * 0.3f;   /* traverse the scene in a few seconds */
        if (cam.move_speed < 1.0f) cam.move_speed = 1.0f;
    }
    glfwSetScrollCallback(win, scroll_cb);

    double last = glfwGetTime();
    VkDevice dev = minirt_get_device(rt);
    VkQueue  queue = minirt_get_queue(rt);

    while (!glfwWindowShouldClose(win)) {
        glfwPollEvents();
        if (glfwGetKey(win, GLFW_KEY_ESCAPE) == GLFW_PRESS) glfwSetWindowShouldClose(win, 1);

        double now = glfwGetTime();
        float dt = (float)(now - last);
        last = now;
        if (dt > 0.1f) dt = 0.1f;

        cam_update(&cam, win, dt);

        /* (re)create the swapchain if the framebuffer size changed */
        int fbw = 0, fbh = 0;
        glfwGetFramebufferSize(win, &fbw, &fbh);
        if (fbw <= 0 || fbh <= 0) continue;
        if (!sc.swapchain || (uint32_t)fbw != sc.width || (uint32_t)fbh != sc.height) {
            vkDeviceWaitIdle(dev);
            swapchain_destroy(rt, &sc);
            if (!swapchain_create(rt, surface, &sc, fbw, fbh)) continue;
        }

        /* --- render params --- */
        minirt_render_params p;
        memset(&p, 0, sizeof(p));
        p.eye = minirt_vec3_make(cam.eye.x, cam.eye.y, cam.eye.z);
        vec3 fwd, cam_right, cam_up;
        cam_basis(&cam, &fwd, &cam_right, &cam_up);
        p.forward = minirt_vec3_make(fwd.x, fwd.y, fwd.z);
        p.up = minirt_vec3_make(cam_up.x, cam_up.y, cam_up.z);
        (void)cam_right;
        vec3 sun = v3_norm(v3(0.35f, -1.0f, -0.5f));
        p.light_dir = minirt_vec3_make(sun.x, sun.y, sun.z);
        p.fov_y = 0.9f;
        p.width = (int)sc.width; p.height = (int)sc.height;
        p.bg_color = minirt_vec3_make(0.05f, 0.06f, 0.08f);
        p.sun_color = minirt_vec3_make(1.0f, 0.96f, 0.87f);
        p.ambient_color = minirt_vec3_make(0.3f, 0.3f, 0.3f);
        p.sun_size = 0.033f;
        p.gamma = 1.2f;
        p.diffuse_strength = 0.7f;
        p.spp = 1;
        p.shadow_samples = 16;
        p.max_steps = 16;

        minirt_begin_frame(rt);

        VkSemaphore acq_sem = minirt_present_acquire_sem(rt);
        uint32_t index = 0;
        VkResult acq = vkAcquireNextImageKHR(dev, sc.swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &index);
        if (acq == VK_ERROR_OUT_OF_DATE_KHR || acq == VK_SUBOPTIMAL_KHR) continue;
        if (acq != VK_SUCCESS) continue;

        overlay_ctx oc = { sc.images[index] };
        minirt_render_to_image_ex(rt, &p, sc.images[index], index, acq_sem, sc.render_done[index], overlay_to_present, &oc);

        VkPresentInfoKHR pi;
        memset(&pi, 0, sizeof(pi));
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &sc.render_done[index];
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc.swapchain;
        pi.pImageIndices = &index;
        vkQueuePresentKHR(queue, &pi);
    }

    vkDeviceWaitIdle(dev);
    swapchain_destroy(rt, &sc);
    vkDestroySurfaceKHR(minirt_get_instance(rt), surface, NULL);
    minirt_destroy(rt);
    mesh_free(&m);
    glfwDestroyWindow(win);
    glfwTerminate();
    return 0;
}
