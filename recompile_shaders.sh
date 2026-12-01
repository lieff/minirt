#!/usr/bin/env sh
# Regenerate the embedded compute shader byte arrays inside minirt.h.
#
# Compiles trace.comp, hit.comp and resolve.comp to SPIR-V with
# glslangValidator, converts them to C byte arrays, and splices those arrays
# into minirt.h between the "BEGIN_SHADER <name>.comp" / "END_SHADER <name>.comp"
# markers.
#
# Usage: ./recompile_shaders.sh
#
# Requires glslangValidator and python3 on PATH.

set -eu

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

if ! command -v glslangValidator >/dev/null 2>&1; then
    echo "error: glslangValidator not found on PATH" >&2
    exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "error: python3 not found on PATH" >&2
    exit 1
fi

# 1. Compile the GLSL sources to SPIR-V.
for shader in trace hit resolve denoise; do
    rm -f "$shader.spv"
    if ! glslangValidator -V --target-env vulkan1.2 -o "$shader.spv" "$shader.comp"; then
        echo "error: $shader.comp failed to compile; minirt.h left untouched" >&2
        rm -f *.spv
        exit 1
    fi
    if [ ! -s "$shader.spv" ]; then
        echo "error: $shader.comp produced no SPIR-V; minirt.h left untouched" >&2
        rm -f *.spv
        exit 1
    fi
done

# 2. Generate the C byte arrays and splice them into minirt.h between the
#    BEGIN_SHADER / END_SHADER markers.
python3 - <<'PY'
import re, sys, os

def array_text(name, spv_path):
    with open(spv_path, 'rb') as f:
        data = f.read()
    lines = ['static const uint8_t %s_spv_data[] = {' % name]
    for i in range(0, len(data), 16):
        chunk = data[i:i + 16]
        lines.append(','.join('0x%02x' % b for b in chunk) + ',')
    lines.append('};')
    return '\n'.join(lines)

with open('minirt.h', 'r') as f:
    text = f.read()

for name in ('trace', 'hit', 'resolve', 'denoise'):
    arr = array_text(name, name + '.spv')
    begin = '/* BEGIN_SHADER %s.comp */' % name
    end = '/* END_SHADER %s.comp */' % name
    # Match whatever is between the markers, including the empty body a freshly
    # added shader has (its array declaration with no bytes, or nothing at all).
    pattern = re.compile(re.escape(begin) + r'.*?' + re.escape(end), re.DOTALL)
    replacement = begin + '\n' + arr + '\n' + end
    text, n = pattern.subn(replacement, text, count=1)
    if n != 1:
        sys.stderr.write('error: marker "%s" not found (or not unique) in minirt.h\n' % begin)
        sys.exit(1)

with open('minirt.h', 'w') as f:
    f.write(text)

print('updated minirt.h (trace + hit + resolve + denoise embedded)')
PY

# 3. Clean up intermediate SPIR-V files.
rm -f trace.spv hit.spv resolve.spv denoise.spv
