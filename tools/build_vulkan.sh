#!/usr/bin/env bash
# Compiles src/kernels/vulkan/*.comp to SPIR-V 1.5 (Vulkan 1.2) using glslangValidator
# and emits src/kernels/vulkan/kernels_spv.h embedded by src/vulkan_bridge.c.
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:$PATH"
DIR="$(cd "$(dirname "$0")/../src/kernels/vulkan" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

compile_one() {
    local name="$1"
    local src="$2"
    shift 2
    glslangValidator -V --target-env vulkan1.2 -I"$DIR" "$@" "$DIR/$src" -o "$TMP/$name.spv" >/dev/null
}

# Ops kernels (15)
compile_one embed_q4_0     ops.comp -DOP_EMBED_Q4_0
compile_one embed_q3_K     ops.comp -DOP_EMBED_Q3_K
compile_one embed_q4_K     ops.comp -DOP_EMBED_Q4_K
compile_one embed_q5_K     ops.comp -DOP_EMBED_Q5_K
compile_one embed_q6_K     ops.comp -DOP_EMBED_Q6_K
compile_one embed_q8_0     ops.comp -DOP_EMBED_Q8_0
compile_one embed_f16      ops.comp -DOP_EMBED_F16
compile_one embed_bf16     ops.comp -DOP_EMBED_BF16
compile_one rms_norm       ops.comp -DOP_RMS_NORM
compile_one add_rms_norm   ops.comp -DOP_ADD_RMS_NORM
compile_one rope_q         ops.comp -DOP_ROPE_Q
compile_one rope_q_split   ops.comp -DOP_ROPE_Q_SPLIT
compile_one kv_store         ops.comp -DOP_KV_STORE
compile_one kv_store_split   ops.comp -DOP_KV_STORE_SPLIT
compile_one kv_store_q8      ops.comp -DOP_KV_STORE_Q8
compile_one kv_store_split_q8 ops.comp -DOP_KV_STORE_SPLIT_Q8
compile_one swiglu         ops.comp -DOP_SWIGLU
compile_one add            ops.comp -DOP_ADD
compile_one argmax         ops.comp -DOP_ARGMAX

# Decode matmul kernels (30 + 10 prefill)
for spec in \
    "q4_0   FMT_Q4_0   512" \
    "q4_1   FMT_Q4_1   512" \
    "q4_K   FMT_Q4_K   256" \
    "q5_K   FMT_Q5_K   256" \
    "q6_K   FMT_Q6_K   256" \
    "q8_0   FMT_Q8_0   256" \
    "f16    FMT_F16    256" \
    "bf16   FMT_BF16   256" \
    "q2_K   FMT_Q2_K   256" \
    "q3_K   FMT_Q3_K   256" \
    "iq4_xs FMT_IQ4_XS 256"
do
    read -r fname fdef r8t <<< "$spec"
    compile_one "mul_mm_dec_${fname}_r1"  matmul_dec.comp "-D${fdef}" -DM_ROWS=1  -DOUT_TILE=4  -DTHREADS=128
    compile_one "mul_mm_dec_${fname}_r8"  matmul_dec.comp "-D${fdef}" -DM_ROWS=8  -DOUT_TILE=16 "-DTHREADS=${r8t}"
    compile_one "mul_mm_dec_${fname}_r16" matmul_dec.comp "-D${fdef}" -DM_ROWS=16 -DOUT_TILE=32 -DTHREADS=256
    compile_one "mul_mm_pre_${fname}"     matmul_pre.comp "-D${fdef}"
done

# Attention kernels (37)
compile_one attn_merge attn.comp -DOP_ATTN_MERGE
for rd in "2 128" "3 64" "3 128" "4 64" "4 128"; do
    read -r r d <<< "$rd"
    compile_one "attn_prefix_b1_r${r}_d${d}"  attn.comp -DOP_ATTN_PREFIX  -DB_VAL=1  "-DR_VAL=${r}" "-DD_VAL=${d}"
    compile_one "attn_prefix_b8_r${r}_d${d}"  attn.comp -DOP_ATTN_PREFIX  -DB_VAL=8  "-DR_VAL=${r}" "-DD_VAL=${d}"
    compile_one "attn_tail_b1_r${r}_d${d}"    attn.comp -DOP_ATTN_TAIL    -DB_VAL=1  "-DR_VAL=${r}" "-DD_VAL=${d}"
    compile_one "attn_tail_b8_r${r}_d${d}"    attn.comp -DOP_ATTN_TAIL    -DB_VAL=8  "-DR_VAL=${r}" "-DD_VAL=${d}"
    compile_one "attn_tail_b16_r${r}_d${d}"   attn.comp -DOP_ATTN_TAIL    -DB_VAL=16 "-DR_VAL=${r}" "-DD_VAL=${d}"
    compile_one "attn_prefill_r${r}_d${d}"    attn.comp -DOP_ATTN_PREFILL            "-DR_VAL=${r}" "-DD_VAL=${d}"
done
# Qwen3-MoE (30B-A3B: 32 heads / 4 kv_heads => R=8, D=128; B=4 keeps LDS at 16 KB)
compile_one "attn_prefix_b1_r8_d128"  attn.comp -DOP_ATTN_PREFIX  -DB_VAL=1 -DR_VAL=8 -DD_VAL=128
compile_one "attn_prefix_b4_r8_d128"  attn.comp -DOP_ATTN_PREFIX  -DB_VAL=4 -DR_VAL=8 -DD_VAL=128
compile_one "attn_tail_b1_r8_d128"    attn.comp -DOP_ATTN_TAIL    -DB_VAL=1 -DR_VAL=8 -DD_VAL=128
compile_one "attn_tail_b8_r8_d128"    attn.comp -DOP_ATTN_TAIL    -DB_VAL=8 -DR_VAL=8 -DD_VAL=128
compile_one "attn_tail_b16_r8_d128"   attn.comp -DOP_ATTN_TAIL    -DB_VAL=16 -DR_VAL=8 -DD_VAL=128
compile_one "attn_prefill_r8_d128"    attn.comp -DOP_ATTN_PREFILL           -DR_VAL=8 -DD_VAL=128

# MoE kernels (18: router + topk + 6 fused gate_up_swiglu + 6 fused down_reduce + 4 streaming)
compile_one moe_router_f32       moe.comp -DOP_MOE_ROUTER_F32
compile_one moe_topk_softmax     moe.comp -DOP_MOE_TOPK_SOFTMAX
compile_one moe_reduce_k         moe.comp -DOP_MOE_REDUCE_K
compile_one moe_gather_rows      moe.comp -DOP_MOE_GATHER_ROWS
compile_one moe_scatter_add_rows moe.comp -DOP_MOE_SCATTER_ADD_ROWS
compile_one moe_zero             moe.comp -DOP_MOE_ZERO
for spec in \
    "q4_K   FMT_Q4_K" \
    "q5_K   FMT_Q5_K" \
    "q6_K   FMT_Q6_K" \
    "q3_K   FMT_Q3_K" \
    "q2_K   FMT_Q2_K" \
    "iq4_xs FMT_IQ4_XS" \
    "f16    FMT_F16"
do
    read -r fname fdef <<< "$spec"
    compile_one "moe_gate_up_swiglu_${fname}" moe.comp -DOP_MOE_GATE_UP_SWIGLU "-D${fdef}"
    compile_one "moe_down_reduce_${fname}"    moe.comp -DOP_MOE_DOWN_REDUCE    "-D${fdef}"
done

# BERT / XLM-RoBERTa encoder kernels (9)
compile_one bert_embed_add       bert.comp -DOP_BERT_EMBED_ADD
compile_one bert_embed_add_batch bert.comp -DOP_BERT_EMBED_ADD_BATCH
compile_one layer_norm           bert.comp -DOP_LAYER_NORM
compile_one add_layer_norm       bert.comp -DOP_ADD_LAYER_NORM
compile_one add_bias             bert.comp -DOP_ADD_BIAS
compile_one add_bias_gelu        bert.comp -DOP_ADD_BIAS_GELU
compile_one attn_bidir           bert.comp -DOP_ATTN_BIDIR
compile_one attn_bidir_batch     bert.comp -DOP_ATTN_BIDIR_BATCH
compile_one gather_rows          bert.comp -DOP_GATHER_ROWS

# Emit C header with all SPIR-V binaries and lookup table
if command -v python3 >/dev/null 2>&1 && python3 --version >/dev/null 2>&1; then
    PY_CMD=(python3)
else
    PY_CMD=(mise x python@3.12.16 -- python3)
fi
"${PY_CMD[@]}" - "$TMP" "$DIR/kernels_spv.h" <<'PY'
import glob, os, struct, sys

tmp, out_path = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(tmp, "*.spv")))
total_bytes = 0

with open(out_path + ".tmp", "w") as f:
    f.write("// Generated by tools/build_vulkan.sh. Do not commit.\n")
    f.write("#pragma once\n#include <stddef.h>\n#include <stdint.h>\n\n")
    entries = []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        data = open(path, "rb").read()
        assert len(data) % 4 == 0, f"{name} size not multiple of 4"
        words = struct.unpack(f"<{len(data)//4}I", data)
        total_bytes += len(data)
        sym = f"bc_spv_{name}"
        entries.append((name, sym, len(words)))
        f.write(f"static const uint32_t {sym}[{len(words)}] = {{\n")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+8])
            f.write(f"    {chunk},\n")
        f.write("};\n")
    f.write("\ntypedef struct { const char *name; const uint32_t *words; size_t word_count; } bc_spv_entry;\n")
    f.write(f"static const bc_spv_entry bc_spv_table[{len(entries)}] = {{\n")
    for name, sym, n in entries:
        f.write(f'    {{ "{name}", {sym}, {n}u }},\n')
    f.write("};\n")
    f.write(f"static const size_t bc_spv_count = {len(entries)}u;\n")

os.replace(out_path + ".tmp", out_path)
print(f"Vulkan SPIR-V kernels ok: {len(entries)} kernels, {total_bytes} bytes")
PY
