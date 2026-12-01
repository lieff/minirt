/* minshot - command-line renderer for minirt, for inspecting and benchmarking.
 *
 * Writes a final image plus any requested intermediate stages, so a broken link
 * in the pipeline is visible instead of inferred.
 *
 *   minshot <model.obj> -o out.bmp [options]
 *
 * Camera options (all optional; the default frames the whole model from
 * outside, which is rarely what you want for an interior - set eye/target):
 *   --eye X,Y,Z            camera position (world units)
 *   --target X,Y,Z         look-at point
 *   --fov DEG              vertical field of view (default 51.6)
 *   --w N --h N            image size (default 640x400)
 *
 * Lighting and render options:
 *   --sun X,Y,Z            direction the light travels (default 0.35,-1,-0.5)
 *   --sun-size A           angular radius of the sun in radians (default 0.033)
 *   --ambient V            ambient strength (default 0.15)
 *   --spp N                samples per pixel (default 1)
 *   --shadow-samples N     shadow rays per hit (default 1)
 *   --gi N                 indirect bounces, 0 = direct only (default 0)
 *   --denoise N            A-Trous passes (default 0)
 *   --denoise-strength V   filter width multiplier (default 1.0)
 *   --gamma V              display gamma (default 2.2)
 *
 * Output options:
 *   --stages               also write <out>_direct.bmp and <out>_indirect.bmp
 *   --repeat N             render N times and report per-stage timings
 *   --no-fixup             load the OBJ without normal cleanup
 */
#include <time.h>
#define main viewer_main_disabled
#include "viewer.c"
#undef main

/* ------------------------------------------------------------- helpers ---- */

static void save_bmp(const char* path, const uint8_t* rgba, int w, int h)
{
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return; }
    int row = (w * 3 + 3) & ~3;
    unsigned data = (unsigned)row * h, fsz = 54 + data;
    unsigned char bh[14] = {'B','M',(unsigned char)fsz,(unsigned char)(fsz>>8),
        (unsigned char)(fsz>>16),(unsigned char)(fsz>>24),0,0,0,0,54,0,0,0};
    unsigned char bi[40] = {0};
    bi[0]=40;
    /* biSizeImage must carry the full pixel-data size, not just its low byte. */
    bi[4]=(unsigned char)w; bi[5]=(unsigned char)(w>>8);
    bi[8]=(unsigned char)h; bi[9]=(unsigned char)(h>>8);
    bi[12]=1; bi[14]=24;
    bi[20]=(unsigned char)data; bi[21]=(unsigned char)(data>>8);
    bi[22]=(unsigned char)(data>>16); bi[23]=(unsigned char)(data>>24);
    fwrite(bh,1,14,f); fwrite(bi,1,40,f);
    unsigned char* r = malloc(row);
    for (int y = h - 1; y >= 0; y--) {
        const uint8_t* s = rgba + (size_t)y * w * 4;
        for (int x = 0; x < w; x++) { r[x*3]=s[x*4+2]; r[x*3+1]=s[x*4+1]; r[x*3+2]=s[x*4]; }
        for (int p = w*3; p < row; p++) r[p] = 0;
        fwrite(r,1,row,f);
    }
    free(r); fclose(f);
}

/* Reads a device-local buffer back to the host (diagnostic only). */
static int read_gpu_buffer(MiniRT* ctx, minirt_gpu_buffer* src, VkDeviceSize size, void* dst)
{
    if (!src || src->buffer == VK_NULL_HANDLE) return 0;
    minirt_gpu_buffer staging;
    memset(&staging, 0, sizeof(staging));
    minirt_create_buffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         &staging);
    if (staging.buffer == VK_NULL_HANDLE) return 0;

    VkCommandBuffer cmd = ctx->command_buffer;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin; memset(&begin, 0, sizeof(begin));
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);
    VkBufferCopy copy = { 0, 0, size };
    vkCmdCopyBuffer(cmd, src->buffer, staging.buffer, 1, &copy);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo sub; memset(&sub, 0, sizeof(sub));
    sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    sub.commandBufferCount = 1; sub.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx->queue, 1, &sub, ctx->fence);
    vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
    vkResetFences(ctx->device, 1, &ctx->fence);

    void* mapped = NULL;
    int ok = 0;
    if (vkMapMemory(ctx->device, staging.memory, 0, size, 0, &mapped) == VK_SUCCESS) {
        memcpy(dst, mapped, (size_t)size);
        vkUnmapMemory(ctx->device, staging.memory);
        ok = 1;
    }
    minirt_destroy_buffer(ctx, &staging);
    return ok;
}

/* Mean |Laplacian| of luminance: a cheap "how noisy is this" proxy. */
static double noise_metric(const uint8_t* px, int w, int h)
{
    double sum = 0; long n = 0;
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            int c = px[((size_t)y*w + x)*4 + 1];
            int l = px[((size_t)(y-1)*w + x)*4 + 1] + px[((size_t)(y+1)*w + x)*4 + 1]
                  + px[((size_t)y*w + x-1)*4 + 1] + px[((size_t)y*w + x+1)*4 + 1];
            sum += fabs(4.0 * c - l); n++;
        }
    return n ? sum / n : 0;
}

/* Tonemaps a linear HDR float buffer so a raw stage can be inspected with the
   same display transform the resolve pass applies. */
static void hdr_to_rgba8(const float* lin, uint8_t* out, int w, int h, float gamma)
{
    for (int i = 0; i < w*h; i++) {
        for (int c = 0; c < 3; c++) {
            float v = lin[i*4 + c];
            if (v < 0.0f) v = 0.0f;
            v = powf(v, 1.0f / gamma);
            if (v > 1.0f) v = 1.0f;
            out[i*4 + c] = (uint8_t)(v * 255.0f + 0.5f);
        }
        out[i*4 + 3] = 255;
    }
    (void)w; (void)h;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int ms_parse_vec3(const char* s, vec3* v)
{
    return sscanf(s, "%f,%f,%f", &v->x, &v->y, &v->z) == 3;
}

static void minshot_usage(const char* argv0)
{
    fprintf(stderr,
        "usage: %s <model.obj> -o out.bmp [options]\n"
        "\n"
        "camera:\n"
        "  --eye X,Y,Z         camera position (world units)\n"
        "  --target X,Y,Z      look-at point\n"
        "  --fov DEG           vertical field of view (default 51.6)\n"
        "  --w N --h N         image size (default 640x400)\n"
        "\n"
        "lighting / render:\n"
        "  --sun X,Y,Z         direction the light travels (default 0.35,-1,-0.5)\n"
        "  --sun-size A        sun angular radius, radians (default 0.033)\n"
        "  --ambient V         ambient strength (default 0.15)\n"
        "  --spp N             samples per pixel (default 1)\n"
        "  --shadow-samples N  shadow rays per hit (default 1)\n"
        "  --gi N              indirect bounces, 0 = direct only (default 0)\n"
        "  --denoise N         A-Trous passes (default 0)\n"
        "  --denoise-strength V  filter width multiplier (default 1.0)\n"
        "  --gamma V           display gamma (default 2.2)\n"
        "\n"
        "output:\n"
        "  --stages            also write <out>_direct.bmp and <out>_indirect.bmp\n"
        "  --repeat N          render N times, report timings\n"
        "  --no-fixup          skip OBJ normal cleanup\n", argv0);
}

/* ------------------------------------------------------------------ main -- */

int main(int argc, char** argv)
{
    const char* obj = NULL;
    const char* out = NULL;
    int haveEye = 0, haveTarget = 0, stages = 0, repeat = 1, fixup = 1;
    vec3 eye = v3(0,0,0), target = v3(0,0,0);
    float fovDeg = 51.6f, sunSize = 0.033f, ambient = 0.15f, gamma = 2.2f;
    float denoiseStrength = 1.0f;
    int W = 640, H = 400, spp = 1, shadowSamples = 1, gi = 0, denoise = 0;
    vec3 sun = v3_norm(v3(0.35f, -1.0f, -0.5f));

    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        #define NEXT() (i + 1 < argc ? argv[++i] : NULL)
        if (!strcmp(a, "-o")) { out = NEXT(); }
        else if (!strcmp(a, "--eye")) { if (!ms_parse_vec3(NEXT(), &eye)) { fprintf(stderr, "bad --eye\n"); return 1; } haveEye = 1; }
        else if (!strcmp(a, "--target")) { if (!ms_parse_vec3(NEXT(), &target)) { fprintf(stderr, "bad --target\n"); return 1; } haveTarget = 1; }
        else if (!strcmp(a, "--sun")) { if (!ms_parse_vec3(NEXT(), &sun)) { fprintf(stderr, "bad --sun\n"); return 1; } sun = v3_norm(sun); }
        else if (!strcmp(a, "--fov")) { const char* v = NEXT(); if (v) fovDeg = (float)atof(v); }
        else if (!strcmp(a, "--w")) { const char* v = NEXT(); if (v) W = atoi(v); }
        else if (!strcmp(a, "--h")) { const char* v = NEXT(); if (v) H = atoi(v); }
        else if (!strcmp(a, "--spp")) { const char* v = NEXT(); if (v) spp = atoi(v); }
        else if (!strcmp(a, "--shadow-samples")) { const char* v = NEXT(); if (v) shadowSamples = atoi(v); }
        else if (!strcmp(a, "--gi")) { const char* v = NEXT(); if (v) gi = atoi(v); }
        else if (!strcmp(a, "--denoise")) { const char* v = NEXT(); if (v) denoise = atoi(v); }
        else if (!strcmp(a, "--denoise-strength")) { const char* v = NEXT(); if (v) denoiseStrength = (float)atof(v); }
        else if (!strcmp(a, "--sun-size")) { const char* v = NEXT(); if (v) sunSize = (float)atof(v); }
        else if (!strcmp(a, "--ambient")) { const char* v = NEXT(); if (v) ambient = (float)atof(v); }
        else if (!strcmp(a, "--gamma")) { const char* v = NEXT(); if (v) gamma = (float)atof(v); }
        else if (!strcmp(a, "--stages")) { stages = 1; }
        else if (!strcmp(a, "--repeat")) { const char* v = NEXT(); if (v) repeat = atoi(v); }
        else if (!strcmp(a, "--no-fixup")) { fixup = 0; }
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { minshot_usage(argv[0]); return 0; }
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a); minshot_usage(argv[0]); return 1; }
        else if (!obj) obj = a;
        else { fprintf(stderr, "unexpected argument %s\n", a); return 1; }
        #undef NEXT
    }
    if (!obj) { minshot_usage(argv[0]); return 1; }
    if (!out) { fprintf(stderr, "-o <out.bmp> is required\n"); return 1; }
    if (W <= 0 || H <= 0) { fprintf(stderr, "bad size\n"); return 1; }
    if (repeat <= 0) { fprintf(stderr, "--repeat must be at least 1\n"); return 1; }
    if (!(spp > 0)) spp = 1;
    if (!(shadowSamples > 0)) shadowSamples = 1;

    /* --- scene --- */
    double t0 = now_ms();
    MiniRT* rt = minirt_create();
    if (!rt) { fprintf(stderr, "minirt_create failed (no ray tracing device?)\n"); return 1; }

    mesh m; mesh_init(&m);
    material_lib mtls; material_lib_init(&mtls);
    if (!load_obj(&m, obj, &mtls)) { fprintf(stderr, "failed to load %s\n", obj); return 1; }
    load_textures(rt, &mtls);

    obj_fixup fx; obj_fixup_default(&fx);
    if (!fixup) fx.check = fx.crease = fx.orient = 0;
    obj_prepare_normals(&m, &fx, obj);

    printf("scene: %d triangles, %d materials, %d textures\n",
           m.tri_count, mtls.count, rt->texture_count);
    double tLoad = now_ms() - t0;

    minirt_model* model = minirt_add_model_ex(rt, "s", m.pos, m.uv, m.nrm,
                                              m.pos_count, m.idx, m.tri_mat, m.tri_count);
    if (!model) { fprintf(stderr, "minirt_add_model failed\n"); return 1; }
    minirt_material* mats = NULL; int mc = 0;
    build_materials(&mtls, &mats, &mc);
    if (mats && mc) { minirt_set_model_materials(rt, model, mats, 0, mc); free(mats); }
    minirt_mat4 id = minirt_mat4_identity();
    if (!minirt_add_instance(rt, model, &id)) { fprintf(stderr, "minirt_add_instance failed\n"); return 1; }

    /* --- camera --- */
    vec3 lo, hi; mesh_bounds(&m, &lo, &hi);
    vec3 centre = v3_mul(v3_add(lo, hi), 0.5f);
    float radius = v3_len(v3_sub(hi, lo)) * 0.5f;
    if (!haveEye) eye = v3_add(centre, v3(0.0f, radius * 0.4f, radius * 1.8f));
    if (!haveTarget) target = centre;

    vec3 fwd = v3_norm(v3_sub(target, eye));
    vec3 upw = v3(0, 1, 0);
    if (fabsf(v3_dot(fwd, upw)) > 0.98f) upw = v3(0, 0, 1);
    vec3 right = v3_norm(v3_cross(fwd, upw));
    vec3 up = v3_norm(v3_cross(right, fwd));

    printf("eye=(%.1f,%.1f,%.1f) target=(%.1f,%.1f,%.1f) fov=%.1f deg  %dx%d\n",
           eye.x, eye.y, eye.z, target.x, target.y, target.z, fovDeg, W, H);
    printf("gi=%d denoise=%d(%.2f) spp=%d shadow=%d\n", gi, denoise, denoiseStrength, spp, shadowSamples);

    minirt_render_params p; memset(&p, 0, sizeof(p));
    p.eye = minirt_vec3_make(eye.x, eye.y, eye.z);
    p.forward = minirt_vec3_make(fwd.x, fwd.y, fwd.z);
    p.up = minirt_vec3_make(up.x, up.y, up.z);
    p.light_dir = minirt_vec3_make(sun.x, sun.y, sun.z);
    p.fov_y = fovDeg * 3.14159265358979f / 180.0f;
    p.width = W; p.height = H;
    p.bg_color = minirt_vec3_make(0.05f, 0.06f, 0.08f);
    p.sun_color = minirt_vec3_make(1.0f, 0.96f, 0.87f);
    p.ambient_color = minirt_vec3_make(ambient, ambient, ambient);
    p.sun_size = sunSize;
    p.gamma = gamma;
    p.diffuse_strength = 0.7f;
    p.spp = spp;
    p.shadow_samples = shadowSamples;
    p.max_steps = 8;
    p.indirect_bounces = gi;
    p.denoise_iterations = denoise;
    p.denoise_strength = denoiseStrength;

    /* --- render --- */
    const uint8_t* final8 = NULL;
    double tRender = 0;
    for (int r = 0; r < repeat; r++) {
        double tr = now_ms();
        minirt_begin_frame(rt);
        if (!minirt_render(rt, &p, &final8)) { fprintf(stderr, "render failed\n"); return 1; }
        tRender += now_ms() - tr;
    }
    tRender /= (double)repeat;   /* minirt_render is synchronous: this is per frame */

    printf("\ntiming: load %.0f ms | render %.2f ms/frame (%.1f fps @ %d spp)\n",
           tLoad, tRender, 1000.0 / tRender, spp);
    if (rt->timestamps_enabled) {
        printf("  build %.2f ms  trace %.2f ms  copy %.2f ms\n",
               rt->stage_build_ms, rt->stage_trace_ms, rt->stage_copy_ms);
    }

    /* --- write --- */
    save_bmp(out, final8, W, H);
    printf("\nfinal    : noise %6.2f  -> %s\n", noise_metric(final8, W, H), out);

    if (stages) {
        float* directHdr = (float*)malloc((size_t)W*H*4*sizeof(float));
        float* indirectHdr = (float*)malloc((size_t)W*H*4*sizeof(float));
        uint8_t* tmp = (uint8_t*)malloc((size_t)W*H*4);
        char path[1024];

        minirt_gpu_buffer* dsrc = (rt->hdr_source != NULL) ? rt->hdr_source : &rt->hdr_buffer;
        minirt_gpu_buffer* isrc = (rt->indirect_source != NULL) ? rt->indirect_source : &rt->indirect_buffer;
        printf("         hdr_source=%s indirect_source=%s\n",
               dsrc == &rt->hdr_buffer ? "hdr_buffer" : "hdr_scratch",
               isrc == &rt->indirect_buffer ? "indirect_buffer" : "indirect_scratch");

        if (read_gpu_buffer(rt, dsrc, (VkDeviceSize)W*H*4*sizeof(float), directHdr)) {
            hdr_to_rgba8(directHdr, tmp, W, H, gamma);
            snprintf(path, sizeof(path), "%s_direct.bmp", out);
            save_bmp(path, tmp, W, H);
            float mn = 1e30f, mx = 0, sum = 0;
            for (int i = 0; i < W*H; i++) {
                float v = directHdr[i*4+1];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += v;
            }
            printf("direct   : linear min %.4f max %.4f mean %.4f | noise %6.2f -> %s\n",
                   mn, mx, sum/(W*H), noise_metric(tmp, W, H), path);
        } else printf("direct   : read back failed\n");

        if (read_gpu_buffer(rt, isrc, (VkDeviceSize)W*H*4*sizeof(float), indirectHdr)) {
            hdr_to_rgba8(indirectHdr, tmp, W, H, gamma);
            snprintf(path, sizeof(path), "%s_indirect.bmp", out);
            save_bmp(path, tmp, W, H);
            float mn = 1e30f, mx = 0, sum = 0;
            for (int i = 0; i < W*H; i++) {
                float v = indirectHdr[i*4+1];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += v;
            }
            printf("indirect : linear min %.4f max %.4f mean %.4f | noise %6.2f -> %s\n",
                   mn, mx, sum/(W*H), noise_metric(tmp, W, H), path);
        } else printf("indirect : read back failed\n");

        free(directHdr); free(indirectHdr); free(tmp);
    }

    minirt_destroy(rt);
    material_lib_free(&mtls);
    mesh_free(&m);
    return 0;
}
