"""Vulkan extras verification suite: BERT encoder kernels, UnigramTokenizer, and Q8 KV cache.

Run on Mesa Lavapipe (CI) or real Vulkan GPU:
  .venv/bin/python tests/test_vulkan_extras.py
"""
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from gguf import GGUFWriter

rng = np.random.default_rng(42)


def run_gate1(name, d):
    r = subprocess.run(["./gate1_run", "kernel", name, d], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"gate1_run {name} exited {r.returncode}: {r.stderr.strip()}")


def split_rope(x, pos, inv_freq):
    angle = np.outer(pos, inv_freq).astype(np.float32)[:, None]
    c, s = np.cos(angle), np.sin(angle)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


def quant_dequant_q8(x):
    """Per-head symmetric int8 reference matching OP_KV_STORE_SPLIT_Q8."""
    # x: [n, G, D]
    max_abs = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype(np.float32)
    inv = np.where(scale > 0.0, 1.0 / scale, 0.0).astype(np.float32)
    q = np.clip(np.rint(x * inv), -127, 127).astype(np.int8)
    return scale.squeeze(-1), q, (q.astype(np.float32) * scale)


def softmax_f64(scores):
    m = np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def test_kv_q8():
    cases = [
        ("q8_qwen3_d128", 19, 16, 8, 128, 64, 16, 5),
        ("q8_gqa_d64", 13, 18, 6, 64, 32, 16, 7),
        ("q8_multi_chunk_d128", 530, 8, 4, 128, 544, 16, 4),
    ]
    for label, n_pre, H, G, D, cap_p, cap_t, t_len in cases:
        R = H // G
        inv_freq = (1000000.0 ** (-2.0 * np.arange(D // 2, dtype=np.float64) / D)).astype("<f4")
        q_pre = (rng.standard_normal((n_pre, H, D)) * 0.5).astype("<f4")
        k_pre = (rng.standard_normal((n_pre, G, D)) * 0.5).astype("<f4")
        v_pre = (rng.standard_normal((n_pre, G, D)) * 0.5).astype("<f4")
        pos_pre = np.arange(n_pre, dtype="<u4")
        rb_pre = (pos_pre * D).astype("<u4")

        q_dec = (rng.standard_normal((1, H, D)) * 0.5).astype("<f4")
        k_tail = (rng.standard_normal((t_len, G, D)) * 0.5).astype("<f4")
        v_tail = (rng.standard_normal((t_len, G, D)) * 0.5).astype("<f4")
        pos_tail = (n_pre + np.arange(t_len, dtype="<u4")).astype("<u4")
        rb_tail = (np.arange(t_len, dtype="<u4") * D).astype("<u4")
        tail_len = np.array([t_len], dtype="<u4")

        with tempfile.TemporaryDirectory() as d:
            np.array([n_pre, H, G, D, cap_p, cap_t, t_len], "<u4").tofile(os.path.join(d, "params.bin"))
            inv_freq.tofile(os.path.join(d, "inv_freq.bin"))
            q_pre.tofile(os.path.join(d, "q_pre.bin"))
            k_pre.tofile(os.path.join(d, "k_pre.bin"))
            v_pre.tofile(os.path.join(d, "v_pre.bin"))
            pos_pre.tofile(os.path.join(d, "pos_pre.bin"))
            rb_pre.tofile(os.path.join(d, "rb_pre.bin"))
            q_dec.tofile(os.path.join(d, "q_dec.bin"))
            k_tail.tofile(os.path.join(d, "k_tail.bin"))
            v_tail.tofile(os.path.join(d, "v_tail.bin"))
            pos_tail.tofile(os.path.join(d, "pos_tail.bin"))
            rb_tail.tofile(os.path.join(d, "rb_tail.bin"))
            tail_len.tofile(os.path.join(d, "tail_len.bin"))

            run_gate1("kv_q8_roundtrip", d)

            got_pre = np.fromfile(os.path.join(d, "prefill_out.bin"), "<f4").reshape(n_pre, H, D)
            got_dec = np.fromfile(os.path.join(d, "decode_out.bin"), "<f4").reshape(H, D)
            sk_raw = np.fromfile(os.path.join(d, "sk_out.bin"), np.uint8).reshape(G, cap_p, D + 4)
            sv_raw = np.fromfile(os.path.join(d, "sv_out.bin"), np.uint8).reshape(G, cap_p, D + 4)

        # Reference rotated K and Q8 dequantized K, V
        k_pre_rot = split_rope(k_pre, pos_pre, inv_freq)
        k_tail_rot = split_rope(k_tail, pos_tail, inv_freq)
        sk_ref, qk_ref, k_pre_dq = quant_dequant_q8(k_pre_rot)
        sv_ref, qv_ref, v_pre_dq = quant_dequant_q8(v_pre)
        _, _, k_tail_dq = quant_dequant_q8(k_tail_rot)
        _, _, v_tail_dq = quant_dequant_q8(v_tail)

        # Check raw Q8 storage layout (scale + int8 bytes)
        got_sk = sk_raw[:, :n_pre, :4].copy().view("<f4").squeeze(-1).T
        got_qk = sk_raw[:, :n_pre, 4:].view(np.int8).transpose(1, 0, 2)
        got_sv = sv_raw[:, :n_pre, :4].copy().view("<f4").squeeze(-1).T
        got_qv = sv_raw[:, :n_pre, 4:].view(np.int8).transpose(1, 0, 2)
        scale_err = max(float(np.max(np.abs(got_sk - sk_ref))), float(np.max(np.abs(got_sv - sv_ref))))
        q_diff = max(int(np.max(np.abs(got_qk.astype(int) - qk_ref.astype(int)))),
                     int(np.max(np.abs(got_qv.astype(int) - qv_ref.astype(int)))))
        assert scale_err < 1e-6, f"{label}: scale_err={scale_err}"
        assert q_diff <= 1, f"{label}: q_diff={q_diff}"

        # Reference prefill attention against exact Q8 dequantized KV and against full FP32 KV
        scale = 1.0 / math.sqrt(D)
        ref_pre_dq = np.zeros((n_pre, H, D), dtype=np.float64)
        ref_pre_f32 = np.zeros((n_pre, H, D), dtype=np.float64)
        for h in range(H):
            g_idx = h // R
            qh = q_pre[:, h, :].astype(np.float64)
            mask = np.triu(np.full((n_pre, n_pre), -1e30), k=1)
            scores_dq = (qh @ k_pre_dq[:, g_idx, :].astype(np.float64).T) * scale + mask
            ref_pre_dq[:, h, :] = softmax_f64(scores_dq) @ v_pre_dq[:, g_idx, :].astype(np.float64)
            scores_f32 = (qh @ k_pre_rot[:, g_idx, :].astype(np.float64).T) * scale + mask
            ref_pre_f32[:, h, :] = softmax_f64(scores_f32) @ v_pre[:, g_idx, :].astype(np.float64)

        err_pre_dq = float(np.max(np.abs(got_pre - ref_pre_dq)))
        err_pre_f32 = float(np.max(np.abs(got_pre - ref_pre_f32)))

        # Reference decode (prefix + tail merged)
        k_all_dq = np.concatenate([k_pre_dq, k_tail_dq], axis=0)
        v_all_dq = np.concatenate([v_pre_dq, v_tail_dq], axis=0)
        k_all_f32 = np.concatenate([k_pre_rot, k_tail_rot], axis=0)
        v_all_f32 = np.concatenate([v_pre, v_tail], axis=0)
        ref_dec_dq = np.zeros((H, D), dtype=np.float64)
        ref_dec_f32 = np.zeros((H, D), dtype=np.float64)
        for h in range(H):
            g_idx = h // R
            qh = q_dec[0, h, :].astype(np.float64)
            w_dq = softmax_f64((qh @ k_all_dq[:, g_idx, :].astype(np.float64).T) * scale)
            ref_dec_dq[h, :] = w_dq @ v_all_dq[:, g_idx, :].astype(np.float64)
            w_f32 = softmax_f64((qh @ k_all_f32[:, g_idx, :].astype(np.float64).T) * scale)
            ref_dec_f32[h, :] = w_f32 @ v_all_f32[:, g_idx, :].astype(np.float64)

        err_dec_dq = float(np.max(np.abs(got_dec - ref_dec_dq)))
        err_dec_f32 = float(np.max(np.abs(got_dec - ref_dec_f32)))
        print(f"  {label:22s} pre_dq={err_pre_dq:.2e} pre_f32={err_pre_f32:.2e} dec_dq={err_dec_dq:.2e} dec_f32={err_dec_f32:.2e} PASS")
        assert err_pre_dq < 5e-4, f"{label}: pre_dq={err_pre_dq}"
        assert err_dec_dq < 5e-4, f"{label}: dec_dq={err_dec_dq}"
        assert err_pre_f32 < 2e-2, f"{label}: pre_f32={err_pre_f32}"
        assert err_dec_f32 < 2e-2, f"{label}: dec_f32={err_dec_f32}"


def test_bert_kernels():
    H, D, E = 16, 64, 1024
    eps = np.float32(1e-5)
    eps_bits = int(eps.view(np.uint32))
    for n in (1, 17, 37):
        x = (rng.standard_normal((n, E)) * 0.5).astype("<f4")
        pos_embd = (rng.standard_normal((n, E)) * 0.1).astype("<f4")
        tok_types = (rng.standard_normal((E,)) * 0.05).astype("<f4")
        res = (rng.standard_normal((n, E)) * 0.5).astype("<f4")
        ln_w = (rng.standard_normal((E,)) * 0.2 + 1.0).astype("<f4")
        ln_b = (rng.standard_normal((E,)) * 0.1).astype("<f4")
        bias = (rng.standard_normal((E,)) * 0.1).astype("<f4")
        q = (rng.standard_normal((n, E)) * 0.4).astype("<f4")
        k = (rng.standard_normal((n, E)) * 0.4).astype("<f4")
        v = (rng.standard_normal((n, E)) * 0.4).astype("<f4")
        x_bias = (rng.standard_normal((n, E)) * 0.7).astype("<f4")
        x_gelu = (rng.standard_normal((n, E)) * 1.2).astype("<f4")

        with tempfile.TemporaryDirectory() as d:
            np.array([n, E, H, D, eps_bits], "<u4").tofile(os.path.join(d, "params.bin"))
            x.tofile(os.path.join(d, "x.bin"))
            pos_embd.tofile(os.path.join(d, "pos_embd.bin"))
            tok_types.tofile(os.path.join(d, "tok_types.bin"))
            res.tofile(os.path.join(d, "res.bin"))
            ln_w.tofile(os.path.join(d, "ln_w.bin"))
            ln_b.tofile(os.path.join(d, "ln_b.bin"))
            bias.tofile(os.path.join(d, "bias.bin"))
            q.tofile(os.path.join(d, "q.bin"))
            k.tofile(os.path.join(d, "k.bin"))
            v.tofile(os.path.join(d, "v.bin"))
            x_bias.tofile(os.path.join(d, "x_bias.bin"))
            x_gelu.tofile(os.path.join(d, "x_gelu.bin"))

            run_gate1("bert_kernels", d)

            got_embed = np.fromfile(os.path.join(d, "out_embed.bin"), "<f4").reshape(n, E)
            got_ln = np.fromfile(os.path.join(d, "out_ln.bin"), "<f4").reshape(n, E)
            got_add_ln = np.fromfile(os.path.join(d, "out_add_ln.bin"), "<f4").reshape(n, E)
            got_bias = np.fromfile(os.path.join(d, "out_bias.bin"), "<f4").reshape(n, E)
            got_gelu = np.fromfile(os.path.join(d, "out_gelu.bin"), "<f4").reshape(n, E)
            got_attn = np.fromfile(os.path.join(d, "out_attn.bin"), "<f4").reshape(n, E)

        ref_embed = x.astype(np.float64) + pos_embd.astype(np.float64) + tok_types.astype(np.float64)
        mean = ref_embed.mean(axis=-1, keepdims=True)
        var = ((ref_embed - mean) ** 2).mean(axis=-1, keepdims=True)
        ref_ln = (ref_embed - mean) / np.sqrt(var + float(eps)) * ln_w + ln_b

        s_add = ref_embed + res.astype(np.float64) + bias.astype(np.float64)
        m2 = s_add.mean(axis=-1, keepdims=True)
        v2 = ((s_add - m2) ** 2).mean(axis=-1, keepdims=True)
        ref_add_ln = (s_add - m2) / np.sqrt(v2 + float(eps)) * ln_w + ln_b

        ref_bias = x_bias.astype(np.float64) + bias.astype(np.float64)
        vg = x_gelu.astype(np.float64) + bias.astype(np.float64)
        ref_gelu = 0.5 * vg * (1.0 + np.tanh(0.7978845608 * (vg + 0.044715 * vg ** 3)))

        q3 = q.astype(np.float64).reshape(n, H, D)
        k3 = k.astype(np.float64).reshape(n, H, D)
        v3 = v.astype(np.float64).reshape(n, H, D)
        ref_attn = np.zeros((n, H, D), dtype=np.float64)
        for h in range(H):
            sc = (q3[:, h, :] @ k3[:, h, :].T) / math.sqrt(D)
            ref_attn[:, h, :] = softmax_f64(sc) @ v3[:, h, :]
        ref_attn = ref_attn.reshape(n, E)

        errs = {
            "embed": float(np.max(np.abs(got_embed - ref_embed))),
            "ln": float(np.max(np.abs(got_ln - ref_ln))),
            "add_ln": float(np.max(np.abs(got_add_ln - ref_add_ln))),
            "bias": float(np.max(np.abs(got_bias - ref_bias))),
            "gelu": float(np.max(np.abs(got_gelu - ref_gelu))),
            "attn": float(np.max(np.abs(got_attn - ref_attn))),
        }
        summary = " ".join(f"{k}={v:.2e}" for k, v in errs.items())
        print(f"  bert_n{n:<16d} {summary} PASS")
        for k, v in errs.items():
            assert v < 1e-4, f"bert n={n} {k}: err={v}"


def test_unigram_tokenizer():
    SP = "\u2581"
    vocab = [
        ("<s>", 0.0),         # 0: bos
        ("<pad>", 0.0),       # 1
        ("</s>", 0.0),        # 2: eos / sep
        ("<unk>", 0.0),       # 3: unk
        (SP + "kuber", -4.0), # 4
        ("netes", -3.5),      # 5
        (SP + "kubernetes", -1.2), # 6 (beats 4+5 = -7.5)
        (SP + "is", -1.0),    # 7
        (SP + "kraków", -1.5),# 8 (multi-byte UTF-8)
        (SP + "fast", -1.1),  # 9
        (SP, -5.0),           # 10
        ("a", -6.0),          # 11
    ]
    with tempfile.TemporaryDirectory() as d:
        gguf_path = os.path.join(d, "head.bin")
        w = GGUFWriter(gguf_path, "bert")
        w.add_token_list([t for t, _ in vocab])
        w.add_token_scores([s for _, s in vocab])
        w.add_bos_token_id(0)
        w.add_eos_token_id(2)
        w.add_unk_token_id(3)
        w.add_bool("tokenizer.ggml.add_space_prefix", True)
        w.add_bool("tokenizer.ggml.remove_extra_whitespaces", True)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

        # Test whitespace collapsing, Viterbi best path (6 over 4+5), UTF-8 Polish, and <unk> fallback
        with open(os.path.join(d, "query.txt"), "w", encoding="utf-8") as f:
            f.write("  kubernetes   is   kraków  ")
        with open(os.path.join(d, "doc.txt"), "w", encoding="utf-8") as f:
            f.write("kubernetes fast z")
        np.array([16, 16], "<u4").tofile(os.path.join(d, "params.bin"))

        run_gate1("unigram_tok", d)
        got_single = np.fromfile(os.path.join(d, "single_out.bin"), "<u4").tolist()
        got_pair = np.fromfile(os.path.join(d, "pair_out.bin"), "<u4").tolist()

        # query raw = [6, 7, 8], doc raw = [6, 9, 10 (space), 3 ('z' unk)]
        want_single = [0, 6, 7, 8, 2]
        want_pair = [0, 6, 7, 8, 2, 2, 6, 9, 10, 3, 2]
        assert got_single == want_single, f"single: got {got_single}, want {want_single}"
        assert got_pair == want_pair, f"pair: got {got_pair}, want {want_pair}"

        # Also test truncation budget on pair (max_pair = 7 -> budget = 3 tokens total)
        np.array([4, 7], "<u4").tofile(os.path.join(d, "params.bin"))
        run_gate1("unigram_tok", d)
        got_single_trunc = np.fromfile(os.path.join(d, "single_out.bin"), "<u4").tolist()
        got_pair_trunc = np.fromfile(os.path.join(d, "pair_out.bin"), "<u4").tolist()
        assert got_single_trunc == [0, 6, 7, 2], f"single trunc: {got_single_trunc}"
        assert len(got_pair_trunc) == 7 and got_pair_trunc[0] == 0 and got_pair_trunc[-1] == 2, f"pair trunc: {got_pair_trunc}"
        print(f"  unigram_tokenizer      single={got_single} pair={got_pair} trunc={got_pair_trunc} PASS")


def main():
    print("Vulkan extras suite (Q8 KV + BERT kernels + UnigramTokenizer):")
    test_kv_q8()
    test_bert_kernels()
    test_unigram_tokenizer()
    print("PASS")


if __name__ == "__main__":
    main()
