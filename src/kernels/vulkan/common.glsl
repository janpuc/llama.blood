// Shared Vulkan 1.2 GLSL 4.60 definitions for llama.blood.
// Uses VK_KHR_buffer_device_address (zero descriptor sets) + 104-byte push constants
// + Vulkan specialization constants (FC_ROWS..FC_CHUNK).
// Subgroup ops use gl_SubgroupSize so every kernel runs natively on both AMD Vega 11
// (gfx902 wave64) and wave32 GPUs / Mesa Lavapipe.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(constant_id = 0) const uint FC_ROWS = 1u;
layout(constant_id = 1) const uint FC_HEADS = 1u;
layout(constant_id = 2) const uint FC_KV_HEADS = 1u;
layout(constant_id = 3) const uint FC_HEAD_DIM = 64u;
layout(constant_id = 4) const uint FC_CHUNK = 512u;
layout(constant_id = 6) const uint FC_KV_Q8 = 0u;

layout(buffer_reference, scalar, buffer_reference_align = 1) buffer BytesBuf  { uint8_t  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer ROI8Buf { int8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16Buf    { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer F16Buf    { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U32A2     { uint     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32Buf    { uint     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer UVec4Buf  { uvec4    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer ROU32A2   { uint  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ROU32Buf  { uint  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer ROU64Buf  { uint64_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ROF32Buf  { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ROUVec2Buf{ uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ROUVec4Buf{ uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer ROVec4Buf{ vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32Buf    { float    v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer Vec2Buf   { vec2     v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Vec4Buf  { vec4     v[]; };

// 104 bytes total (guaranteed <= 128 bytes on every Vulkan 1.0+ GPU).
// ptr[i] holds the exact byte-offset buffer device address bound at slot i.
// u[0..9] holds packed uint32 parameter words (primary params at 0..7, optional secondary at 8..9).
layout(push_constant, scalar) uniform PC {
    uint64_t ptr[8];
    uint     u[10];
} pc;

const float FLT_MAX_VAL = 3.402823466e+38;

// Unaligned 2-byte half and 4-byte uint32 loads from byte-addressed GGUF weight blocks.
float load_f16(uint64_t addr) {
    uint16_t h = U16Buf(addr).v[0];
    return unpackHalf2x16(uint(h)).x;
}

uint load_u32_unaligned(uint64_t addr) {
    return U32A2(addr).v[0];
}

int load_i8(uint64_t addr) {
    int b = int(BytesBuf(addr).v[0]);
    return b >= 128 ? b - 256 : b;
}

uint load_u8(uint64_t addr) {
    return uint(BytesBuf(addr).v[0]);
}

// Decode 8 weights at input k + 8 * part (k multiple of 32, part in 0..3) of a weight row.
void decode8_q4_0(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 32u) * 18ul;
    float d = load_f16(b);
    uint shift = 4u * (part >> 1u);
    uint64_t q = b + 2ul + uint64_t(8u * (part & 1u));
    uint c0 = (load_u32_unaligned(q) >> shift) & 0x0F0F0F0Fu;
    uint c1 = (load_u32_unaligned(q + 4ul) >> shift) & 0x0F0F0F0Fu;
    w[0] = (float(c0 & 255u) - 8.0) * d;
    w[1] = (float((c0 >> 8u) & 255u) - 8.0) * d;
    w[2] = (float((c0 >> 16u) & 255u) - 8.0) * d;
    w[3] = (float((c0 >> 24u) & 255u) - 8.0) * d;
    w[4] = (float(c1 & 255u) - 8.0) * d;
    w[5] = (float((c1 >> 8u) & 255u) - 8.0) * d;
    w[6] = (float((c1 >> 16u) & 255u) - 8.0) * d;
    w[7] = (float((c1 >> 24u) & 255u) - 8.0) * d;
}

void decode8_q4_1(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 32u) * 20ul;
    float d = load_f16(b);
    float m = load_f16(b + 2ul);
    uint shift = 4u * (part >> 1u);
    uint64_t q = b + 4ul + uint64_t(8u * (part & 1u));
    uint c0 = (load_u32_unaligned(q) >> shift) & 0x0F0F0F0Fu;
    uint c1 = (load_u32_unaligned(q + 4ul) >> shift) & 0x0F0F0F0Fu;
    w[0] = float(c0 & 255u) * d + m;
    w[1] = float((c0 >> 8u) & 255u) * d + m;
    w[2] = float((c0 >> 16u) & 255u) * d + m;
    w[3] = float((c0 >> 24u) & 255u) * d + m;
    w[4] = float(c1 & 255u) * d + m;
    w[5] = float((c1 >> 8u) & 255u) * d + m;
    w[6] = float((c1 >> 16u) & 255u) * d + m;
    w[7] = float((c1 >> 24u) & 255u) * d + m;
}

void decode8_q4_K(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 256u) * 144ul;
    uint64_t sc = b + 4ul;
    uint j = (k % 256u) / 32u;
    uint shift = 4u * (j & 1u);
    uint ls = j < 4u ? (load_u8(sc + uint64_t(j)) & 63u)
                     : ((load_u8(sc + uint64_t(j + 4u)) & 15u) | ((load_u8(sc + uint64_t(j - 4u)) >> 6u) << 4u));
    uint lm = j < 4u ? (load_u8(sc + uint64_t(j + 4u)) & 63u)
                     : ((load_u8(sc + uint64_t(j + 4u)) >> 4u) | ((load_u8(sc + uint64_t(j)) >> 6u) << 4u));
    float d = load_f16(b) * float(ls);
    float m = load_f16(b + 2ul) * float(lm);
    uint64_t q = b + 16ul + uint64_t(32u * (j >> 1u) + 8u * part);
    uint c0 = (load_u32_unaligned(q) >> shift) & 0x0F0F0F0Fu;
    uint c1 = (load_u32_unaligned(q + 4ul) >> shift) & 0x0F0F0F0Fu;
    w[0] = float(c0 & 255u) * d - m;
    w[1] = float((c0 >> 8u) & 255u) * d - m;
    w[2] = float((c0 >> 16u) & 255u) * d - m;
    w[3] = float((c0 >> 24u) & 255u) * d - m;
    w[4] = float(c1 & 255u) * d - m;
    w[5] = float((c1 >> 8u) & 255u) * d - m;
    w[6] = float((c1 >> 16u) & 255u) * d - m;
    w[7] = float((c1 >> 24u) & 255u) * d - m;
}

void decode8_q5_K(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 256u) * 176ul;
    uint64_t sc = b + 4ul;
    uint j = (k % 256u) / 32u;
    uint shift = 4u * (j & 1u);
    uint ls = j < 4u ? (load_u8(sc + uint64_t(j)) & 63u)
                     : ((load_u8(sc + uint64_t(j + 4u)) & 15u) | ((load_u8(sc + uint64_t(j - 4u)) >> 6u) << 4u));
    uint lm = j < 4u ? (load_u8(sc + uint64_t(j + 4u)) & 63u)
                     : ((load_u8(sc + uint64_t(j + 4u)) >> 4u) | ((load_u8(sc + uint64_t(j)) >> 6u) << 4u));
    float d = load_f16(b) * float(ls);
    float m = load_f16(b + 2ul) * float(lm);
    uint64_t q = b + 48ul + uint64_t(32u * (j >> 1u) + 8u * part);
    uint64_t qh = b + 16ul + uint64_t(8u * part);
    uint c0 = (load_u32_unaligned(q) >> shift) & 0x0F0F0F0Fu;
    uint c1 = (load_u32_unaligned(q + 4ul) >> shift) & 0x0F0F0F0Fu;
    uint h0 = (load_u32_unaligned(qh) >> j) & 0x01010101u;
    uint h1 = (load_u32_unaligned(qh + 4ul) >> j) & 0x01010101u;
    c0 |= (h0 << 4u);
    c1 |= (h1 << 4u);
    w[0] = float(c0 & 255u) * d - m;
    w[1] = float((c0 >> 8u) & 255u) * d - m;
    w[2] = float((c0 >> 16u) & 255u) * d - m;
    w[3] = float((c0 >> 24u) & 255u) * d - m;
    w[4] = float(c1 & 255u) * d - m;
    w[5] = float((c1 >> 8u) & 255u) * d - m;
    w[6] = float((c1 >> 16u) & 255u) * d - m;
    w[7] = float((c1 >> 24u) & 255u) * d - m;
}

void decode8_q6_K(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 256u) * 210ul;
    uint h = (k % 256u) / 128u;
    uint s = (k % 128u) / 32u;
    uint lshift = 4u * (s >> 1u);
    uint hshift = 2u * s;
    uint64_t lo = b + uint64_t(64u * h + 32u * (s & 1u) + 8u * part);
    uint64_t hi = b + 128ul + uint64_t(32u * h + 8u * part);
    float d = load_f16(b + 208ul) * float(load_i8(b + 192ul + uint64_t(8u * h + 2u * s + (part >> 1u))));
    uint l0 = load_u32_unaligned(lo) >> lshift;
    uint u0 = load_u32_unaligned(hi) >> hshift;
    uint c0 = (l0 & 0x0F0F0F0Fu) | ((u0 & 0x03030303u) << 4u);
    uint l1 = load_u32_unaligned(lo + 4ul) >> lshift;
    uint u1 = load_u32_unaligned(hi + 4ul) >> hshift;
    uint c1 = (l1 & 0x0F0F0F0Fu) | ((u1 & 0x03030303u) << 4u);
    w[0] = (float(c0 & 255u) - 32.0) * d;
    w[1] = (float((c0 >> 8u) & 255u) - 32.0) * d;
    w[2] = (float((c0 >> 16u) & 255u) - 32.0) * d;
    w[3] = (float((c0 >> 24u) & 255u) - 32.0) * d;
    w[4] = (float(c1 & 255u) - 32.0) * d;
    w[5] = (float((c1 >> 8u) & 255u) - 32.0) * d;
    w[6] = (float((c1 >> 16u) & 255u) - 32.0) * d;
    w[7] = (float((c1 >> 24u) & 255u) - 32.0) * d;
}

void decode8_q8_0(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 32u) * 34ul;
    float d = load_f16(b);
    uint q0 = load_u32_unaligned(b + 2ul + uint64_t(8u * part));
    uint q1 = load_u32_unaligned(b + 6ul + uint64_t(8u * part));
    w[0] = float(bitfieldExtract(int(q0), 0, 8)) * d;
    w[1] = float(bitfieldExtract(int(q0), 8, 8)) * d;
    w[2] = float(bitfieldExtract(int(q0), 16, 8)) * d;
    w[3] = float(bitfieldExtract(int(q0), 24, 8)) * d;
    w[4] = float(bitfieldExtract(int(q1), 0, 8)) * d;
    w[5] = float(bitfieldExtract(int(q1), 8, 8)) * d;
    w[6] = float(bitfieldExtract(int(q1), 16, 8)) * d;
    w[7] = float(bitfieldExtract(int(q1), 24, 8)) * d;
}

void decode8_f16(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t p = row + uint64_t(k + 8u * part) * 2ul;
    for (uint i = 0u; i < 8u; i++) {
        w[i] = load_f16(p + uint64_t(i) * 2ul);
    }
}

void decode8_bf16(uint64_t row, uint k, uint part, out float w[8]) {
    U16Buf p = U16Buf(row + uint64_t(k + 8u * part) * 2ul);
    for (uint i = 0u; i < 8u; i++) {
        w[i] = uintBitsToFloat(uint(p.v[i]) << 16u);
    }
}

void decode8_q2_K(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 256u) * 84ul;
    float d = load_f16(b + 80ul);
    float dmin = load_f16(b + 82ul);
    uint k0 = (k % 256u) + 8u * part;
    uint is = k0 >> 4u;
    uint sc = load_u8(b + uint64_t(is));
    float dl = d * float(sc & 15u);
    float ml = dmin * float(sc >> 4u);
    uint h = k0 >> 7u;
    uint rem = k0 & 127u;
    uint q = rem >> 5u;
    uint idx = rem & 31u;
    uint shift = 2u * q;
    uint64_t qp = b + 16ul + uint64_t(32u * h + idx);
    for (uint i = 0u; i < 8u; i++) {
        uint v = (load_u8(qp + uint64_t(i)) >> shift) & 3u;
        w[i] = dl * float(v) - ml;
    }
}

void decode8_q3_K(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 256u) * 110ul;
    float d = load_f16(b + 108ul);
    uint s0 = load_u32_unaligned(b + 96ul);
    uint s1 = load_u32_unaligned(b + 100ul);
    uint s2 = load_u32_unaligned(b + 104ul);
    uint k0 = (k % 256u) + 8u * part;
    uint is = k0 >> 4u;
    uint word = 0u;
    if (is < 4u)       word = (s0 & 0x0F0F0F0Fu) | ((s2 & 0x03030303u) << 4u);
    else if (is < 8u)  word = (s1 & 0x0F0F0F0Fu) | (((s2 >> 2u) & 0x03030303u) << 4u);
    else if (is < 12u) word = ((s0 >> 4u) & 0x0F0F0F0Fu) | (((s2 >> 4u) & 0x03030303u) << 4u);
    else               word = ((s1 >> 4u) & 0x0F0F0F0Fu) | (((s2 >> 6u) & 0x03030303u) << 4u);
    int sc = int((word >> (8u * (is & 3u))) & 0xFFu) - 32;
    float dl = d * float(sc);
    uint h = k0 >> 7u;
    uint rem = k0 & 127u;
    uint q = rem >> 5u;
    uint idx = rem & 31u;
    uint shift = 2u * q;
    uint hbit = 4u * h + q;
    uint64_t qp = b + 32ul + uint64_t(32u * h + idx);
    uint64_t hp = b + uint64_t(idx);
    for (uint i = 0u; i < 8u; i++) {
        int lo = int((load_u8(qp + uint64_t(i)) >> shift) & 3u);
        int hi = (((load_u8(hp + uint64_t(i)) >> hbit) & 1u) != 0u) ? 0 : 4;
        w[i] = dl * float(lo - hi);
    }
}

const float IQ4NL_TBL[16] = float[16](
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
       1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
);

void decode8_iq4_xs(uint64_t row, uint k, uint part, out float w[8]) {
    uint64_t b = row + uint64_t(k / 256u) * 136ul;
    float d = load_f16(b);
    uint scales_h = uint(U16Buf(b + 2ul).v[0]);
    uint ib = (k % 256u) >> 5u;
    uint sl = load_u8(b + 4ul + uint64_t(ib >> 1u));
    uint ls = ((sl >> (4u * (ib & 1u))) & 15u) | (((scales_h >> (2u * ib)) & 3u) << 4u);
    float dl = d * float(int(ls) - 32);
    uint shift = (part >= 2u) ? 4u : 0u;
    uint64_t qp = b + 8ul + uint64_t(16u * ib + 8u * (part & 1u));
    for (uint i = 0u; i < 8u; i++) {
        uint nib = (load_u8(qp + uint64_t(i)) >> shift) & 15u;
        w[i] = dl * IQ4NL_TBL[nib];
    }
}

// Pure float32 Dekker TwoProd + Knuth TwoSum exact FMA (hardware-FMA independent).
float exact_fma(float a, float b, float c) {
    precise float ca = a * 4097.0;
    precise float ah = ca - (ca - a);
    precise float al = a - ah;
    precise float cb = b * 4097.0;
    precise float bh = cb - (cb - b);
    precise float bl = b - bh;
    precise float p = a * b;
    precise float e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    precise float s = p + c;
    precise float v = s - p;
    precise float t = (p - (s - v)) + (c - v);
    precise float res = s + (t + e);
    return res;
}

// NumPy 2.3 Cody-Waite float32 cos/sin using exact_fma for bit-exact RoPE parity
// across all Vulkan drivers (Lavapipe, AMD RADV, Intel ANV, NVIDIA).
vec2 np_cos_sin(float x) {
    precise float q = roundEven(x * uintBitsToFloat(0x3f22f983u)); // 0x1.45f306p-1
    precise float r = exact_fma(q, -uintBitsToFloat(0x3fc90fd8u), x);   // -0x1.921fb0p+00
    r = exact_fma(q, -uintBitsToFloat(0x34a8885au), r);                 // -0x1.5110b4p-22
    r = exact_fma(q, -uintBitsToFloat(0x27c234c4u), r);                 // -0x1.846988p-48
    precise float r2 = r * r;
    precise float cp = exact_fma(uintBitsToFloat(0x37cc730bu), r2, -uintBitsToFloat(0x3ab6036eu));
    cp = exact_fma(cp, r2, uintBitsToFloat(0x3d2aaa9eu));
    cp = exact_fma(cp, r2, -0.5);
    cp = exact_fma(cp, r2, 1.0);
    precise float sp = exact_fma(uintBitsToFloat(0x363e9ddeu), r2, -uintBitsToFloat(0x395035ddu));
    sp = exact_fma(sp, r2, uintBitsToFloat(0x3c0888cdu));
    sp = exact_fma(sp, r2, -uintBitsToFloat(0x3e2aaaabu));
    sp = sp * r2;
    sp = exact_fma(sp, r, r);
    int iq = int(roundEven(q));
    int ic = iq + 1;
    float s = (iq & 1) == 0 ? sp : cp;
    float c = (ic & 1) == 0 ? sp : cp;
    if ((iq & 2) == 2) s = -s;
    if ((ic & 2) == 2) c = -c;
    return vec2(c, s);
}

vec2 rot_pair(float a, float b, float f, uint pos) {
    precise float angle = float(pos) * f;
    vec2 cs = np_cos_sin(angle);
    float c = cs.x;
    float s = cs.y;
    precise float ac = a * c;
    precise float bs = b * s;
    precise float as = a * s;
    precise float bc = b * c;
    precise float rx = ac - bs;
    precise float ry = as + bc;
    return vec2(rx, ry);
}
