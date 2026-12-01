Mini RT
==========

A dependency-light, **single-header** hardware ray tracing library in C, built on
Vulkan ray queries. It traces triangle meshes against a two-level acceleration
structure (per-model BLAS + a TLAS of instances) using an embedded compute
shader, and supports both an offscreen readback path and a native present path.

![](screenshot.jpg)
![](screenshot_indirect.jpg)

## Requirements

- A Vulkan-capable GPU with hardware ray tracing (NVIDIA RTX, AMD RDNA2+, Intel Arc, etc.).
- The Vulkan SDK (headers + loader).
- GLFW (only for the interactive `viewer.c` demo; the library itself has no GLFW dependency).

## Quick start

Copy `minirt.h` next to your code and include it in exactly one translation
unit with `MINIRT_IMPLEMENTATION` defined:

```c
#define MINIRT_IMPLEMENTATION
#include "minirt.h"

int main(void) {
    MiniRT* rt = minirt_create();          /* creates instance + device */
    if (!rt) return 1;

    float verts[9] = { 0,0,0, 1,0,0, 0,1,0 };   /* one triangle */
    uint32_t idx[3] = { 0, 1, 2 };
    minirt_model* model = minirt_add_model(rt, "tri", verts, 3, idx, 1);

    minirt_mat4 ident = minirt_mat4_identity();
    minirt_instance* inst = minirt_add_instance(rt, model, &ident);

    minirt_begin_frame(rt);

    /* render offscreen */
    minirt_render_params p;
    memset(&p, 0, sizeof(p));
    p.eye = minirt_vec3_make(0.25f, 0.25f, 1.0f);
    p.forward = minirt_vec3_make(0, 0, -1);
    p.up = minirt_vec3_make(0, 1, 0);
    p.light_dir = minirt_vec3_make(0.3f, -0.5f, -0.8f);
    p.fov_y = 0.6f; p.width = 64; p.height = 64;
    p.bg_color = minirt_vec3_make(0.25f, 0.28f, 0.35f);
    p.sun_color = minirt_vec3_make(1, 0.96f, 0.87f);
    p.ambient_color = minirt_vec3_make(0.3f, 0.3f, 0.3f);
    p.sun_size = 0.033f; p.gamma = 1.2f; p.diffuse_strength = 0.7f;
    p.spp = 1; p.shadow_samples = 4; p.max_steps = 16;

    const uint8_t* rgba = NULL;
    if (minirt_render(rt, &p, &rgba)) {
        /* rgba is width*height*4 bytes of RGBA8, top-down */
    }

    minirt_destroy(rt);
    return 0;
}
```

Build (link the Vulkan loader):

```
cc example.c -o example -lvulkan -lm
```

## Interactive demo (`viewer.c`)

`viewer.c` is a minimal OBJ viewer: it loads an `.obj` file (or generates a
small procedural scene of spheres and boxes if none is given) and lets you fly
around it. A small example scene is included as [`scene.obj`](scene.obj).

```
./viewer [file.obj]
```

Controls:

| Key       | Action            |
|-----------|-------------------|
| W / S     | forward / back    |
| A / D     | strafe left / right|
| Q / E     | down / up         |
| mouse drag| look around       |
| Esc       | quit              |

Build (requires GLFW):

```
cc -O2 viewer.c -o viewer -I. $(pkg-config --cflags --libs glfw3) -lvulkan -lm
```

## API overview

- **Lifecycle** — `minirt_create()` / `minirt_create_with_extensions()` /
  `minirt_create_with_device()` / `minirt_destroy()`.
- **Models** — `minirt_add_model[_ex]`, `minirt_find_model`, `minirt_update_model[_ex]`,
  `minirt_remove_model`, `minirt_compact`.
- **Instances** — `minirt_add_instance[_ex]`, `minirt_set_instance_transform`,
  `minirt_set_instance_parent`, hierarchy helpers.
- **Materials** — `minirt_set_model_materials`, `minirt_model_material_*`.
- **Textures** — `minirt_add_texture[_ex]`, `minirt_import_texture[_ex]`,
  `minirt_remove_texture`, `minirt_texture_index`.
- **Ray query** — `minirt_ray_query`, `minirt_ray_query_batch`.
- **Rendering** — `minirt_begin_frame`, `minirt_render`, `minirt_render_to_image[_ex]`,
  `minirt_present_acquire_sem`, `minirt_commit`.
- **Profiling** — `minirt_enable_timestamps`, `minirt_get_gpu_stage_times`.

The header itself is the most complete documentation: every function has a
comment above its declaration.

## License

MIT or public domain (Unlicense) — choose whichever you prefer. See
[`LICENSE`](LICENSE).

## Interesting links

* https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html
* https://github.com/jbikker/lighthouse2
* https://github.com/jbikker/tinybvh
* https://github.com/Sirtsu55/Vulray
* https://github.com/nvpro-samples/vk_mini_path_tracer
* https://github.com/jacquespillet/SVGF
