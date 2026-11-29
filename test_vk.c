#define MINIRT_IMPLEMENTATION
#include "minirt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void make_identity(minirt_mat4* m)
{
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            m->m[r][c] = (r == c) ? 1.0f : 0.0f;
}

/* Writes top-down RGBA8 pixels as a 24-bit bottom-up BMP. */
static void save_bmp(const char* path, const uint8_t* rgba, int width, int height)
{
    if (rgba == NULL || width <= 0 || height <= 0) return;
    FILE* f = fopen(path, "wb");
    if (f == NULL) { printf("FAIL: cannot open %s for writing\n", path); return; }

    int row_size = (width * 3 + 3) & ~3;  /* 24-bit BGR, 4-byte aligned */
    uint32_t data_size = (uint32_t)row_size * (uint32_t)height;
    uint32_t file_size = 14 + 40 + data_size;

    /* BITMAPFILEHEADER (14 bytes) */
    uint8_t bmfh[14] = { 0 };
    bmfh[0] = 'B'; bmfh[1] = 'M';
    bmfh[2] = (uint8_t)(file_size & 0xFF);
    bmfh[3] = (uint8_t)((file_size >> 8) & 0xFF);
    bmfh[4] = (uint8_t)((file_size >> 16) & 0xFF);
    bmfh[5] = (uint8_t)((file_size >> 24) & 0xFF);
    bmfh[10] = 54; /* offset to pixel data */
    fwrite(bmfh, 1, 14, f);

    /* BITMAPINFOHEADER (40 bytes), 24 bpp */
    uint8_t bmih[40] = { 0 };
    bmih[0] = 40;
    bmih[4] = (uint8_t)(width & 0xFF);
    bmih[5] = (uint8_t)((width >> 8) & 0xFF);
    bmih[6] = (uint8_t)((width >> 16) & 0xFF);
    bmih[7] = (uint8_t)((width >> 24) & 0xFF);
    bmih[8] = (uint8_t)(height & 0xFF);
    bmih[9] = (uint8_t)((height >> 8) & 0xFF);
    bmih[10] = (uint8_t)((height >> 16) & 0xFF);
    bmih[11] = (uint8_t)((height >> 24) & 0xFF);
    bmih[12] = 1;  /* planes */
    bmih[14] = 24; /* bits per pixel */
    bmih[20] = (uint8_t)(data_size & 0xFF);
    bmih[21] = (uint8_t)((data_size >> 8) & 0xFF);
    bmih[22] = (uint8_t)((data_size >> 16) & 0xFF);
    bmih[23] = (uint8_t)((data_size >> 24) & 0xFF);
    fwrite(bmih, 1, 40, f);

    uint8_t* row = (uint8_t*)malloc((size_t)row_size);
    if (row == NULL) { fclose(f); return; }
    for (int y = height - 1; y >= 0; y--)
    {
        const uint8_t* src = rgba + (size_t)y * width * 4;
        for (int x = 0; x < width; x++)
        {
            row[x * 3 + 0] = src[x * 4 + 2]; /* B */
            row[x * 3 + 1] = src[x * 4 + 1]; /* G */
            row[x * 3 + 2] = src[x * 4 + 0]; /* R */
        }
        for (int p = width * 3; p < row_size; p++) row[p] = 0;
        fwrite(row, 1, (size_t)row_size, f);
    }
    free(row);
    fclose(f);
    printf("ok:   saved %s (%dx%d)\n", path, width, height);
}

int main(void)
{
    MiniRT* rt = minirt_create();
    if (rt == NULL) { printf("FAIL: create\n"); return 1; }
    printf("ok: create (device ready)\n");

    /* A triangle in the XY plane at z=0, normal +z. */
    float verts[9] = {
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };
    uint32_t idx[3] = { 0, 1, 2 };

    minirt_model* m0 = minirt_add_model(rt, NULL, verts, 3, idx, 1);
    printf("%s: add model\n", m0 != NULL ? "ok" : "FAIL");

    minirt_mat4 ident;
    make_identity(&ident);
    minirt_instance* i0 = minirt_add_instance(rt, m0, &ident);
    printf("%s: add instance\n", i0 != NULL ? "ok" : "FAIL");

    minirt_begin_frame(rt);

    /* Ray from above, straight down. */
    minirt_vec3 origin = { 0.25f, 0.25f, 1.0f };
    minirt_vec3 dir = { 0.0f, 0.0f, -1.0f };
    minirt_hit hit;
    bool h = minirt_ray_query(rt, origin, dir, 10.0f, &hit);
    printf("%s: ray hit (tri=%d t=%.3f)\n",
           h ? "ok" : "FAIL", hit.triangle, hit.t);
    if (h && hit.model == m0 && hit.triangle == 0 && fabsf(hit.t - 1.0f) < 0.01f)
        printf("ok:   ray hit is model 0 triangle 0 t~1\n");
    else
        printf("FAIL: wrong hit\n");

    /* Render a small frame offscreen. */
    minirt_render_params params;
    memset(&params, 0, sizeof(params));
    params.eye.x = 0.25f; params.eye.y = 0.25f; params.eye.z = 1.0f;
    params.forward.x = 0.0f; params.forward.y = 0.0f; params.forward.z = -1.0f;
    params.up.x = 0.0f; params.up.y = 1.0f; params.up.z = 0.0f;
    params.light_dir.x = 0.3f; params.light_dir.y = -0.5f; params.light_dir.z = -0.8f;
    params.fov_y = 0.6f;
    params.width = 64;
    params.height = 64;
    params.bg_color.x = 0.25f; params.bg_color.y = 0.28f; params.bg_color.z = 0.35f;
    params.sun_color.x = 1.0f; params.sun_color.y = 0.96f; params.sun_color.z = 0.87f;
    params.ambient_color.x = 0.3f; params.ambient_color.y = 0.3f; params.ambient_color.z = 0.3f;
    params.sun_size = 0.033f;
    params.gamma = 1.2f;
    params.diffuse_strength = 0.7f;
    params.spp = 1;
    params.shadow_samples = 4;
    params.max_steps = 16;

    const uint8_t* out = NULL;
    bool r = minirt_render(rt, &params, &out);
    printf("%s: render offscreen\n", r ? "ok" : "FAIL");
    uint32_t first = 0;
    if (r)
    {
        first = ((const uint32_t*)out)[0];
        printf("ok:   first pixel = 0x%08x\n", first);
        save_bmp("minirt_frame.bmp", out, params.width, params.height);
    }

    /* Test minirt_render_to_image (present path) with a real image + readback. */
    {
        VkDevice dev = minirt_get_device(rt);
        uint32_t qf = minirt_get_queue_family(rt);
        VkQueue queue = minirt_get_queue(rt);

        VkCommandPoolCreateInfo cpi;
        memset(&cpi, 0, sizeof(cpi));
        cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpi.queueFamilyIndex = qf;
        VkCommandPool pool;
        vkCreateCommandPool(dev, &cpi, NULL, &pool);

        VkCommandBufferAllocateInfo cai;
        memset(&cai, 0, sizeof(cai));
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cb;
        vkAllocateCommandBuffers(dev, &cai, &cb);

        VkFenceCreateInfo fci;
        memset(&fci, 0, sizeof(fci));
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence;
        vkCreateFence(dev, &fci, NULL, &fence);

        /* RGBA8 image: TRANSFER_DST for render_to_image, TRANSFER_SRC for readback. */
        VkImageCreateInfo ici;
        memset(&ici, 0, sizeof(ici));
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent.width = 64;
        ici.extent.height = 64;
        ici.extent.depth = 1;
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img;
        vkCreateImage(dev, &ici, NULL, &img);

        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(dev, img, &req);
        VkMemoryAllocateInfo ai;
        memset(&ai, 0, sizeof(ai));
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = minirt_find_memory_type(rt, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory mem;
        vkAllocateMemory(dev, &ai, NULL, &mem);
        vkBindImageMemory(dev, img, mem, 0);

        bool ri = minirt_render_to_image(rt, &params, img);
        printf("%s: render to image\n", ri ? "ok" : "FAIL");

        /* Read back: SHADER_READ_ONLY -> TRANSFER_SRC, copy image -> host buffer. */
        minirt_gpu_buffer staging;
        minirt_create_buffer(rt, 64 * 64 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &staging);

        VkImageSubresourceRange sr;
        memset(&sr, 0, sizeof(sr));
        sr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        sr.baseMipLevel = 0; sr.levelCount = 1; sr.baseArrayLayer = 0; sr.layerCount = 1;

        VkCommandBufferBeginInfo begin;
        memset(&begin, 0, sizeof(begin));
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &begin);

        VkImageMemoryBarrier bar;
        memset(&bar, 0, sizeof(bar));
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.image = img;
        bar.subresourceRange = sr;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, NULL, 0, NULL, 1, &bar);

        VkBufferImageCopy region;
        memset(&region, 0, sizeof(region));
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageExtent.width = 64;
        region.imageExtent.height = 64;
        region.imageExtent.depth = 1;
        vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1, &region);
        vkEndCommandBuffer(cb);

        VkSubmitInfo submit;
        memset(&submit, 0, sizeof(submit));
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        vkQueueSubmit(queue, 1, &submit, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);

        void* mapped = NULL;
        vkMapMemory(dev, staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        uint32_t first_img = ((const uint32_t*)mapped)[0];
        vkUnmapMemory(dev, staging.memory);
        printf("ok:   image first pixel = 0x%08x\n", first_img);
        if (first_img == first)
            printf("ok:   matches offscreen first pixel\n");
        else
            printf("FAIL: image first pixel differs (offscreen 0x%08x)\n", first);

        vkDestroyFence(dev, fence, NULL);
        vkFreeCommandBuffers(dev, pool, 1, &cb);
        vkDestroyCommandPool(dev, pool, NULL);
        minirt_destroy_buffer(rt, &staging);
        vkDestroyImage(dev, img, NULL);
        vkFreeMemory(dev, mem, NULL);
    }

    minirt_destroy(rt);
    printf("\nDONE\n");
    return 0;
}
