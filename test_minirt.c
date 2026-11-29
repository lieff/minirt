/* Smoke test for minirt.h (single-header Vulkan hardware ray tracer). */
#define MINIRT_IMPLEMENTATION
#include "minirt.h"

#include <stdio.h>
#include <string.h>
#include <math.h>

static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } \
    else { printf("ok:   %s\n", msg); } \
} while (0)

static void make_identity(minirt_mat4* m)
{
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            m->m[r][c] = (r == c) ? 1.0f : 0.0f;
}

static void make_translation(minirt_mat4* m, float x, float y, float z)
{
    make_identity(m);
    m->m[0][3] = x;
    m->m[1][3] = y;
    m->m[2][3] = z;
}

static void make_scale(minirt_mat4* m, float s)
{
    make_identity(m);
    m->m[0][0] = s;
    m->m[1][1] = s;
    m->m[2][2] = s;
}

/* A triangle in the XY plane at z = z0, normal +z. */
static void make_tri(float z0, float* verts, uint32_t* idx)
{
    verts[0] = 0.0f; verts[1] = 0.0f; verts[2] = z0;
    verts[3] = 1.0f; verts[4] = 0.0f; verts[5] = z0;
    verts[6] = 0.0f; verts[7] = 1.0f; verts[8] = z0;
    idx[0] = 0; idx[1] = 1; idx[2] = 2;
}

int main(void)
{
    MiniRT* rt = minirt_create();
    CHECK(rt != NULL, "create context");

    /* --- Test 1: single triangle, direct hit --- */
    float verts[9];
    uint32_t idx[3];
    make_tri(0.0f, verts, idx);
    minirt_model* m0 = minirt_add_model(rt, "m0", verts, 3, idx, 1);
    CHECK(m0 != NULL, "add model 0");

    minirt_mat4 ident;
    make_identity(&ident);
    minirt_instance* i0 = minirt_add_instance(rt, m0, &ident);
    CHECK(i0 != NULL, "add instance 0");

    minirt_begin_frame(rt);

    minirt_hit hit;
    minirt_vec3 o = { 0.25f, 0.25f, 1.0f };
    minirt_vec3 d = { 0.0f, 0.0f, -1.0f };
    bool h = minirt_ray_query(rt, o, d, 10.0f, &hit);
    CHECK(h, "ray hits triangle");
    CHECK(h && hit.model == m0, "hit model is m0");
    CHECK(h && hit.instance == i0, "hit instance is i0");
    CHECK(h && hit.triangle == 0, "hit triangle is 0");
    CHECK(h && fabsf(hit.t - 1.0f) < 1e-4f, "hit t ~ 1");

    /* --- Test 2: miss --- */
    minirt_vec3 d_up = { 0.0f, 0.0f, 1.0f };
    h = minirt_ray_query(rt, o, d_up, 10.0f, &hit);
    CHECK(!h, "ray pointing away misses");

    /* --- Test 3: update_model (refit) --- */
    make_tri(2.0f, verts, idx);
    minirt_update_model(rt, m0, verts, 3);
    minirt_begin_frame(rt);
    /* from (0.25,0.25,1) downward should now miss (triangle at z=2) */
    o.z = 1.0f; d.z = -1.0f;
    h = minirt_ray_query(rt, o, d, 10.0f, &hit);
    CHECK(!h, "after moving triangle up, old ray misses");
    /* from above (z=5) downward should hit at t=3 */
    o.z = 5.0f;
    h = minirt_ray_query(rt, o, d, 10.0f, &hit);
    CHECK(h && fabsf(hit.t - 3.0f) < 1e-4f, "after move, new ray hits at t~3");

    /* --- Test 4: second model + instance transform --- */
    float verts1[9];
    uint32_t idx1[3];
    make_tri(0.0f, verts1, idx1);
    minirt_model* m1 = minirt_add_model(rt, "m1", verts1, 3, idx1, 1);
    CHECK(m1 != NULL, "add model 1");

    minirt_mat4 tr;
    make_translation(&tr, 0.0f, 0.0f, 0.0f);
    minirt_instance* i1 = minirt_add_instance(rt, m1, &tr);
    CHECK(i1 != NULL, "add instance 1");
    minirt_begin_frame(rt);

    /* Both models now overlap at z=0 plane (model 0 moved to z=2, model 1 at z=0).
       A downward ray from z=1 should hit model 1. */
    o.z = 1.0f; d.z = -1.0f;
    h = minirt_ray_query(rt, o, d, 10.0f, &hit);
    CHECK(h && hit.model == m1, "downward ray hits model 1 (instances overlap correctly)");

    /* Move instance 1 up to z=4; ray from z=1 should now hit nothing. */
    make_translation(&tr, 0.0f, 0.0f, 4.0f);
    minirt_set_instance_transform(rt, i1, &tr);
    minirt_begin_frame(rt);
    h = minirt_ray_query(rt, o, d, 10.0f, &hit);
    CHECK(!h, "after moving instance up, ray misses");

    /* Scale test: scale instance down and check it still hits. */
    minirt_mat4 sc;
    make_scale(&sc, 0.5f);
    minirt_set_instance_transform(rt, i1, &sc);
    minirt_begin_frame(rt);
    h = minirt_ray_query(rt, o, d, 10.0f, &hit);
    CHECK(h && hit.model == m1, "scaled instance still hit, model 1");

    /* --- Test 5: remove + compact (stable handles) --- */
    float verts2[9];
    uint32_t idx2[3];
    make_tri(-1.0f, verts2, idx2);
    minirt_model* m2 = minirt_add_model(rt, "m2", verts2, 3, idx2, 1);
    CHECK(m2 != NULL, "add model 2");

    minirt_mat4 ident2;
    make_identity(&ident2);
    minirt_instance* i2 = minirt_add_instance(rt, m2, &ident2);
    CHECK(i2 != NULL, "add instance 2");
    minirt_begin_frame(rt);

    /* Remove model 1 (the z=0 triangle) and its instance. */
    minirt_remove_model(rt, m1);
    CHECK(minirt_model_count(rt) == 2, "after remove, 2 models remain");
    CHECK(minirt_instance_count(rt) == 2, "after remove, 2 instances remain (m0, m2)");

    minirt_compact(rt);
    CHECK(minirt_model_count(rt) == 2, "after compact, 2 models remain");
    CHECK(minirt_instance_count(rt) == 2, "after compact, 2 instances remain");
    minirt_begin_frame(rt);

    /* model 2 (z=-1) is still reachable through its stable handle; a downward
       ray from z=1 hits it at t=2. */
    o.z = 1.0f; d.z = -1.0f;
    h = minirt_ray_query(rt, o, d, 10.0f, &hit);
    CHECK(h, "after compact, ray hits the z=-1 model");
    CHECK(h && hit.model == m2, "after compact, hit model is still m2 (stable handle)");
    CHECK(h && fabsf(hit.t - 2.0f) < 1e-4f, "after compact, hit t ~ 2");

    /* Name lookup. */
    CHECK(minirt_find_model(rt, "m2") == m2, "find_model by name returns m2");
    CHECK(minirt_find_model(rt, "m1") == NULL, "find_model by removed name returns NULL");

    /* --- Test 6: hierarchy + names + enumeration --- */
    float verts3[9];
    uint32_t idx3[3];
    make_tri(0.0f, verts3, idx3);
    minirt_model* m3 = minirt_add_model(rt, "m3", verts3, 3, idx3, 1);
    CHECK(m3 != NULL, "add model 3");

    minirt_mat4 id3;
    make_identity(&id3);
    minirt_mat4 child_local;
    make_translation(&child_local, 0.0f, 0.0f, 2.0f);
    minirt_instance* ip = minirt_add_instance_ex(rt, m3, &id3, "parent", NULL);
    minirt_instance* ic = minirt_add_instance_ex(rt, m3, &child_local, "child", ip);
    CHECK(ip != NULL && ic != NULL, "add hierarchical instances");
    minirt_begin_frame(rt);

    CHECK(minirt_find_instance(rt, "child") == ic, "find_instance by name");
    CHECK(minirt_instance_name(ic) != NULL && strcmp(minirt_instance_name(ic), "child") == 0, "instance name");
    CHECK(minirt_instance_parent(ic) == ip, "instance parent");
    CHECK(minirt_instance_child_count(ip) == 1, "parent child count");
    CHECK(minirt_instance_child_at(ip, 0) == ic, "parent child at 0");

    minirt_mat4 wt;
    minirt_instance_get_world_transform(ic, &wt);
    CHECK(fabsf(wt.m[2][3] - 2.0f) < 1e-4f, "child world z == 2");

    minirt_mat4 parent_move;
    make_translation(&parent_move, 0.0f, 0.0f, 3.0f);
    minirt_set_instance_transform(rt, ip, &parent_move);
    minirt_begin_frame(rt);
    minirt_instance_get_world_transform(ic, &wt);
    CHECK(fabsf(wt.m[2][3] - 5.0f) < 1e-4f, "child world z == 5 after parent move");

    /* --- Test 7: enumeration --- */
    CHECK(minirt_model_at(rt, 0) != NULL, "model_at(0) non-null");
    CHECK(minirt_model_at(rt, -1) == NULL, "model_at(-1) null");
    CHECK(minirt_model_at(rt, 9999) == NULL, "model_at(9999) null");
    CHECK(minirt_instance_at(rt, 0) != NULL, "instance_at(0) non-null");
    CHECK(minirt_instance_at(rt, -1) == NULL, "instance_at(-1) null");

    /* --- Test 8: textures (name/find/remove) --- */
    uint8_t tex_px[4] = { 255, 0, 0, 255 };
    minirt_texture* t0 = minirt_add_texture_ex(rt, tex_px, 1, 1, "tex0");
    CHECK(t0 != NULL, "add texture ex");
    CHECK(minirt_find_texture(rt, "tex0") == t0, "find_texture by name");
    CHECK(minirt_texture_count(rt) == 1, "texture_count == 1");
    CHECK(minirt_texture_index(rt, t0) >= 0, "texture_index >= 0");
    minirt_remove_texture(rt, t0);
    CHECK(minirt_texture_count(rt) == 0, "texture_count == 0 after remove");
    CHECK(minirt_find_texture(rt, "tex0") == NULL, "find_texture after remove");
    minirt_begin_frame(rt); /* drains the deferred texture destruction */

    minirt_destroy(rt);

    if (g_fail == 0)
    {
        printf("\nALL TESTS PASSED\n");
        return 0;
    }
    printf("\n%d TEST(S) FAILED\n", g_fail);
    return 1;
}
