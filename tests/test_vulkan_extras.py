"""Vulkan extras verification suite: BERT encoder kernels, batched BERT, UnigramTokenizer,
Q8 KV cache, and 3-stage multi-node pipeline-parallel GPU fabric end-to-end parity.

Run on Mesa Lavapipe (CI) or real Vulkan GPU:
  .venv/bin/python tests/test_vulkan_extras.py
"""
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
from gguf import GGMLQuantizationType, GGUFWriter, quants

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


def test_bert_batch_kernels():
    H, D, E = 16, 64, 1024
    lens = [5, 13, 2, 19]
    total = sum(lens)
    n_seqs = len(lens)
    max_pos = max(lens)

    x = (rng.standard_normal((total, E)) * 0.5).astype("<f4")
    pos_embd = (rng.standard_normal((max_pos, E)) * 0.1).astype("<f4")
    tok_types = (rng.standard_normal((E,)) * 0.05).astype("<f4")
    q = (rng.standard_normal((total, E)) * 0.4).astype("<f4")
    k = (rng.standard_normal((total, E)) * 0.4).astype("<f4")
    v = (rng.standard_normal((total, E)) * 0.4).astype("<f4")

    pos_ids = []
    seq_bounds = []
    cls_rows = []
    off = 0
    for sl in lens:
        cls_rows.append(off)
        for p in range(sl):
            pos_ids.append(p)
            seq_bounds.extend([off, off + sl])
        off += sl

    with tempfile.TemporaryDirectory() as d:
        np.array([total, E, H, D, n_seqs], "<u4").tofile(os.path.join(d, "params.bin"))
        x.tofile(os.path.join(d, "x.bin"))
        pos_embd.tofile(os.path.join(d, "pos_embd.bin"))
        tok_types.tofile(os.path.join(d, "tok_types.bin"))
        np.array(pos_ids, "<u4").tofile(os.path.join(d, "pos_ids.bin"))
        q.tofile(os.path.join(d, "q.bin"))
        k.tofile(os.path.join(d, "k.bin"))
        v.tofile(os.path.join(d, "v.bin"))
        np.array(seq_bounds, "<u4").tofile(os.path.join(d, "seq_bounds.bin"))
        np.array(cls_rows, "<u4").tofile(os.path.join(d, "cls_rows.bin"))

        run_gate1("bert_batch_kernels", d)

        got_embed = np.fromfile(os.path.join(d, "out_embed.bin"), "<f4").reshape(total, E)
        got_attn = np.fromfile(os.path.join(d, "out_attn.bin"), "<f4").reshape(total, E)
        got_gather = np.fromfile(os.path.join(d, "out_gather.bin"), "<f4").reshape(n_seqs, E)

    ref_embed = x.astype(np.float64) + pos_embd[pos_ids].astype(np.float64) + tok_types.astype(np.float64)
    q3 = q.astype(np.float64).reshape(total, H, D)
    k3 = k.astype(np.float64).reshape(total, H, D)
    v3 = v.astype(np.float64).reshape(total, H, D)
    ref_attn = np.zeros((total, H, D), dtype=np.float64)
    off = 0
    for sl in lens:
        for h in range(H):
            sc = (q3[off:off + sl, h, :] @ k3[off:off + sl, h, :].T) / math.sqrt(D)
            ref_attn[off:off + sl, h, :] = softmax_f64(sc) @ v3[off:off + sl, h, :]
        off += sl
    ref_attn = ref_attn.reshape(total, E)
    ref_gather = ref_attn[cls_rows]

    err_e = float(np.max(np.abs(got_embed - ref_embed)))
    err_a = float(np.max(np.abs(got_attn - ref_attn)))
    err_g = float(np.max(np.abs(got_gather - ref_gather)))
    print(f"  bert_batch_4seqs       embed={err_e:.2e} attn={err_a:.2e} gather={err_g:.2e} PASS")
    assert err_e < 1e-4, f"bert_batch embed={err_e}"
    assert err_a < 1e-4, f"bert_batch attn={err_a}"
    assert err_g < 1e-4, f"bert_batch gather={err_g}"


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_health(port, proc=None, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            _, err = proc.communicate(timeout=5)
            raise RuntimeError(f"server on port {port} exited early ({proc.returncode}):\n{err.decode('utf-8', 'replace')}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.1)
    extra = ""
    if proc is not None:
        proc.terminate()
        try:
            _, err = proc.communicate(timeout=5)
            extra = "\n" + err.decode("utf-8", "replace")
        except Exception:
            pass
    raise RuntimeError(f"server on port {port} did not become healthy in {timeout}s{extra}")


def _chat(port, messages, max_tokens=12, temperature=0.0):
    payload = {
        "model": "tiny-qwen3",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60.0) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _write_tiny_qwen3_gguf(path, perturb_output=0.0):
    r = np.random.default_rng(12345)
    n_layers, n_embd, n_ff, heads, kv_heads, head_dim = 6, 512, 512, 4, 2, 128
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim

    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    tokens = [b2u[b] for b in range(256)] + ["ab", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    types = [1] * 257 + [3, 3, 3]
    n_vocab = len(tokens)

    w = GGUFWriter(path, "qwen3")
    w.add_uint32("qwen3.block_count", n_layers)
    w.add_uint32("qwen3.embedding_length", n_embd)
    w.add_uint32("qwen3.feed_forward_length", n_ff)
    w.add_uint32("qwen3.attention.head_count", heads)
    w.add_uint32("qwen3.attention.head_count_kv", kv_heads)
    w.add_uint32("qwen3.attention.key_length", head_dim)
    w.add_uint32("qwen3.context_length", 256)
    w.add_float32("qwen3.rope.freq_base", 1000000.0)
    w.add_float32("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_array("tokenizer.ggml.merges", ["a b"])
    w.add_bool("tokenizer.ggml.add_bos_token", False)
    w.add_uint32("tokenizer.ggml.eos_token_id", 258)
    w.add_string("tokenizer.chat_template", "<|im_start|>")

    def f16(shape, scale=0.06):
        return (r.standard_normal(shape) * scale).astype(np.float16)

    def f32_ones(n_len):
        return (1.0 + r.standard_normal((n_len,)) * 0.05).astype(np.float32)

    w.add_tensor("token_embd.weight", f16((n_vocab, n_embd), 0.15))
    w.add_tensor("output_norm.weight", f32_ones(n_embd))
    out_w = (r.standard_normal((n_vocab, n_embd)) * 0.25)
    if perturb_output > 0.0:
        r2 = np.random.default_rng(999)
        out_w = out_w + r2.standard_normal((n_vocab, n_embd)) * perturb_output
    w.add_tensor("output.weight", out_w.astype(np.float16))
    for l in range(n_layers):
        p = f"blk.{l}."
        w.add_tensor(p + "attn_norm.weight", f32_ones(n_embd))
        w.add_tensor(p + "attn_q_norm.weight", f32_ones(head_dim))
        w.add_tensor(p + "attn_k_norm.weight", f32_ones(head_dim))
        w.add_tensor(p + "attn_q.weight", f16((q_dim, n_embd)))
        w.add_tensor(p + "attn_k.weight", f16((kv_dim, n_embd)))
        w.add_tensor(p + "attn_v.weight", f16((kv_dim, n_embd)))
        w.add_tensor(p + "attn_output.weight", f16((n_embd, q_dim)))
        w.add_tensor(p + "ffn_norm.weight", f32_ones(n_embd))
        w.add_tensor(p + "ffn_gate.weight", f16((n_ff, n_embd)))
        w.add_tensor(p + "ffn_up.weight", f16((n_ff, n_embd)))
        w.add_tensor(p + "ffn_down.weight", f16((n_embd, n_ff)))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_fabric_pipeline_e2e():
    srv_bin = "./llama-blood-server"
    if not os.path.exists(srv_bin):
        print("  fabric_pipeline_3stage SKIP (no ./llama-blood-server)")
        return

    msg1 = [{"role": "user", "content": "hello world from blood fabric"}]
    msg2 = [
        {"role": "user", "content": "hello world from blood fabric"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next turn"},
    ]

    with tempfile.TemporaryDirectory() as d:
        gguf_path = os.path.join(d, "tiny-qwen3.gguf")
        _write_tiny_qwen3_gguf(gguf_path)

        # 1. Single-node baseline
        p_single = _free_port()
        proc_s = subprocess.Popen(
            [srv_bin, gguf_path, "--port", str(p_single), "--ctx", "256", "--tail", "64", "--agents", "1", "--kv-q8"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            _wait_health(p_single, proc_s)
            ref1 = _chat(p_single, msg1, max_tokens=10, temperature=0.0)
            ref2 = _chat(p_single, msg2, max_tokens=10, temperature=0.0)
        finally:
            if proc_s.poll() is None:
                proc_s.terminate()
                proc_s.wait(timeout=10)

        # 2. 3-stage pipeline: coordinator [0..2) -> worker1 [2..4) -> worker2 [4..6)
        p_coord, p_w1, h_w1, p_w2, h_w2 = (_free_port() for _ in range(5))
        procs = []
        try:
            procs.append(subprocess.Popen(
                [srv_bin, gguf_path, "--worker", "--layer-start", "4", "--layer-end", "6",
                 "--port", str(p_w2), "--health-port", str(h_w2), "--ctx", "256", "--tail", "64", "--agents", "1", "--kv-q8"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            procs.append(subprocess.Popen(
                [srv_bin, gguf_path, "--worker", "--layer-start", "2", "--layer-end", "4",
                 "--port", str(p_w1), "--health-port", str(h_w1), "--ctx", "256", "--tail", "64", "--agents", "1", "--kv-q8"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            _wait_health(h_w1, procs[1])
            _wait_health(h_w2, procs[0])
            procs.append(subprocess.Popen(
                [srv_bin, gguf_path, "--layer-start", "0", "--layer-end", "2",
                 "--peers", f"127.0.0.1:{p_w1},127.0.0.1:{p_w2}",
                 "--port", str(p_coord), "--ctx", "256", "--tail", "64", "--agents", "1", "--kv-q8"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            _wait_health(p_coord, procs[2])

            got1 = _chat(p_coord, msg1, max_tokens=10, temperature=0.0)
            got2 = _chat(p_coord, msg2, max_tokens=10, temperature=0.0)
            got_sampled = _chat(p_coord, msg1, max_tokens=6, temperature=0.8)

            assert got1 == ref1, f"fabric turn1 mismatch: got={got1!r} ref={ref1!r}"
            assert got2 == ref2, f"fabric turn2 mismatch: got={got2!r} ref={ref2!r}"
            assert len(got_sampled) > 0, "fabric sampled output empty"
            print(f"  fabric_pipeline_3stage turn1=exact turn2=exact sampled_len={len(got_sampled)} PASS")
        except Exception:
            for idx, pr in enumerate(procs):
                pr.terminate()
                try:
                    _, err = pr.communicate(timeout=5)
                    sys.stderr.write(f"--- fabric proc {idx} stderr ---\n{err.decode('utf-8', 'replace')}\n")
                except Exception:
                    pass
            raise
        finally:
            for pr in procs:
                if pr.poll() is None:
                    pr.terminate()
                    try:
                        pr.wait(timeout=5)
                    except Exception:
                        pr.kill()


def _metrics(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10.0) as r:
        return r.read().decode("utf-8")


def _write_tiny_qwen3moe_gguf(path):
    """Synthesizes a 6-layer qwen3moe GGUF with R=8, D=128 (matching Qwen3-30B-A3B geometry)
    and 8 experts (top-2 routing) to exercise MoE routing, LRU GPU hot-cache eviction, and
    3-stage multi-node MoE pipeline parity."""
    r = np.random.default_rng(54321)
    n_layers, n_embd, n_ff_exp = 6, 512, 256
    heads, kv_heads, head_dim = 8, 1, 128  # R = 8, D = 128
    n_experts, n_experts_used = 8, 2
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim

    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    tokens = [b2u[b] for b in range(256)] + ["ab", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    types = [1] * 257 + [3, 3, 3]
    n_vocab = len(tokens)

    w = GGUFWriter(path, "qwen3moe")
    w.add_uint32("qwen3moe.block_count", n_layers)
    w.add_uint32("qwen3moe.embedding_length", n_embd)
    w.add_uint32("qwen3moe.feed_forward_length", n_ff_exp)
    w.add_uint32("qwen3moe.expert_feed_forward_length", n_ff_exp)
    w.add_uint32("qwen3moe.expert_count", n_experts)
    w.add_uint32("qwen3moe.expert_used_count", n_experts_used)
    w.add_uint32("qwen3moe.attention.head_count", heads)
    w.add_uint32("qwen3moe.attention.head_count_kv", kv_heads)
    w.add_uint32("qwen3moe.attention.key_length", head_dim)
    w.add_uint32("qwen3moe.context_length", 256)
    w.add_float32("qwen3moe.rope.freq_base", 10000000.0)
    w.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_array("tokenizer.ggml.merges", ["a b"])
    w.add_bool("tokenizer.ggml.add_bos_token", False)
    w.add_uint32("tokenizer.ggml.eos_token_id", 258)
    w.add_string("tokenizer.chat_template", "<|im_start|>")

    def f16(shape, scale=0.06):
        return (r.standard_normal(shape) * scale).astype(np.float16)

    def f32(shape, scale=0.1):
        return (r.standard_normal(shape) * scale).astype(np.float32)

    def f32_ones(n_len):
        return (1.0 + r.standard_normal((n_len,)) * 0.05).astype(np.float32)

    w.add_tensor("token_embd.weight", f16((n_vocab, n_embd), 0.15))
    w.add_tensor("output_norm.weight", f32_ones(n_embd))
    w.add_tensor("output.weight", f16((n_vocab, n_embd), 0.25))
    for l in range(n_layers):
        p = f"blk.{l}."
        w.add_tensor(p + "attn_norm.weight", f32_ones(n_embd))
        w.add_tensor(p + "attn_q_norm.weight", f32_ones(head_dim))
        w.add_tensor(p + "attn_k_norm.weight", f32_ones(head_dim))
        w.add_tensor(p + "attn_q.weight", f16((q_dim, n_embd)))
        w.add_tensor(p + "attn_k.weight", f16((kv_dim, n_embd)))
        w.add_tensor(p + "attn_v.weight", f16((kv_dim, n_embd)))
        w.add_tensor(p + "attn_output.weight", f16((n_embd, q_dim)))
        w.add_tensor(p + "ffn_norm.weight", f32_ones(n_embd))
        w.add_tensor(p + "ffn_gate_inp.weight", f32((n_experts, n_embd), 0.3))
        w.add_tensor(p + "ffn_gate_exps.weight", f16((n_experts, n_ff_exp, n_embd)))
        w.add_tensor(p + "ffn_up_exps.weight", f16((n_experts, n_ff_exp, n_embd)))
        w.add_tensor(p + "ffn_down_exps.weight", f16((n_experts, n_embd, n_ff_exp)))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_qwen3moe_fabric_e2e():
    srv_bin = "./llama-blood-server"
    if not os.path.exists(srv_bin):
        print("  qwen3moe_fabric_3stage SKIP (no ./llama-blood-server)")
        return

    msg1 = [{"role": "user", "content": "hello world from qwen3 moe"}]
    msg2 = [
        {"role": "user", "content": "hello world from qwen3 moe"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "another turn"},
    ]

    with tempfile.TemporaryDirectory() as d:
        gguf_path = os.path.join(d, "tiny-qwen3moe.gguf")
        _write_tiny_qwen3moe_gguf(gguf_path)

        # 1. Single-node MoE baseline with tiny 1 MiB expert cache (forces real LRU evictions!)
        p_single = _free_port()
        proc_s = subprocess.Popen(
            [srv_bin, gguf_path, "--port", str(p_single), "--ctx", "256", "--tail", "64",
             "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            _wait_health(p_single, proc_s)
            ref1 = _chat(p_single, msg1, max_tokens=10, temperature=0.0)
            ref2 = _chat(p_single, msg2, max_tokens=10, temperature=0.0)
            m_single = _metrics(p_single)
            assert "llamacpp:moe_cache_misses_total" in m_single, f"missing moe metrics:\n{m_single}"
        finally:
            if proc_s.poll() is None:
                proc_s.terminate()
                proc_s.wait(timeout=10)

        # 2. 3-stage MoE pipeline: [0..2) -> [2..4) -> [4..6) with LRU cache on every stage
        p_coord, p_w1, h_w1, p_w2, h_w2 = (_free_port() for _ in range(5))
        procs = []
        try:
            procs.append(subprocess.Popen(
                [srv_bin, gguf_path, "--worker", "--layer-start", "4", "--layer-end", "6",
                 "--port", str(p_w2), "--health-port", str(h_w2), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            procs.append(subprocess.Popen(
                [srv_bin, gguf_path, "--worker", "--layer-start", "2", "--layer-end", "4",
                 "--port", str(p_w1), "--health-port", str(h_w1), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            _wait_health(h_w1, procs[1])
            _wait_health(h_w2, procs[0])
            procs.append(subprocess.Popen(
                [srv_bin, gguf_path, "--layer-start", "0", "--layer-end", "2",
                 "--peers", f"127.0.0.1:{p_w1},127.0.0.1:{p_w2}",
                 "--port", str(p_coord), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            _wait_health(p_coord, procs[2])

            got1 = _chat(p_coord, msg1, max_tokens=10, temperature=0.0)
            got2 = _chat(p_coord, msg2, max_tokens=10, temperature=0.0)
            got_sampled = _chat(p_coord, msg1, max_tokens=6, temperature=0.8)

            assert got1 == ref1, f"moe fabric turn1 mismatch: got={got1!r} ref={ref1!r}"
            assert got2 == ref2, f"moe fabric turn2 mismatch: got={got2!r} ref={ref2!r}"
            assert len(got_sampled) > 0, "moe fabric sampled output empty"
            print(f"  qwen3moe_fabric_3stage turn1=exact turn2=exact sampled_len={len(got_sampled)} PASS")
        except Exception:
            for idx, pr in enumerate(procs):
                pr.terminate()
                try:
                    _, err = pr.communicate(timeout=5)
                    sys.stderr.write(f"--- moe proc {idx} stderr ---\n{err.decode('utf-8', 'replace')}\n")
                except Exception:
                    pass
            raise
        finally:
            for pr in procs:
                if pr.poll() is None:
                    pr.terminate()
                    try:
                        pr.wait(timeout=5)
                    except Exception:
                        pr.kill()


def test_speculative_decoding_e2e():
    srv_bin = "./llama-blood-server"
    if not os.path.exists(srv_bin):
        print("  speculative_decoding SKIP (no ./llama-blood-server)")
        return

    msg1 = [{"role": "user", "content": "speculative decoding test prompt"}]
    msg2 = [
        {"role": "user", "content": "speculative decoding test prompt"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "follow up question"},
    ]

    with tempfile.TemporaryDirectory() as d:
        target_path = os.path.join(d, "target.gguf")
        draft_path = os.path.join(d, "draft.gguf")
        moe_path = os.path.join(d, "moe_target.gguf")
        _write_tiny_qwen3_gguf(target_path, perturb_output=0.0)
        _write_tiny_qwen3_gguf(draft_path, perturb_output=0.12)
        _write_tiny_qwen3moe_gguf(moe_path)

        # 1. Dense baseline (no draft)
        p_base = _free_port()
        pr_base = subprocess.Popen(
            [srv_bin, target_path, "--port", str(p_base), "--ctx", "256", "--tail", "64", "--agents", "1", "--kv-q8"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            _wait_health(p_base, pr_base)
            ref1 = _chat(p_base, msg1, max_tokens=14, temperature=0.0)
            ref2 = _chat(p_base, msg2, max_tokens=14, temperature=0.0)
        finally:
            if pr_base.poll() is None:
                pr_base.terminate()
                pr_base.wait(timeout=10)

        # 2. Single-node speculative decoding with perturbed draft (forces accept + reject + truncate)
        p_spec = _free_port()
        pr_spec = subprocess.Popen(
            [srv_bin, target_path, "--draft-model", draft_path, "--draft-k", "4",
             "--port", str(p_spec), "--ctx", "256", "--tail", "64", "--agents", "1", "--kv-q8"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            _wait_health(p_spec, pr_spec)
            got1 = _chat(p_spec, msg1, max_tokens=14, temperature=0.0)
            got2 = _chat(p_spec, msg2, max_tokens=14, temperature=0.0)
            m_spec = _metrics(p_spec)
            assert got1 == ref1, f"spec single turn1 mismatch: got={got1!r} ref={ref1!r}"
            assert got2 == ref2, f"spec single turn2 mismatch: got={got2!r} ref={ref2!r}"
            assert "llamacpp:speculative_drafted_total" in m_spec, f"missing spec metrics:\n{m_spec}"
        finally:
            if pr_spec.poll() is None:
                pr_spec.terminate()
                pr_spec.wait(timeout=10)

        # 3. 3-stage MoE baseline vs 3-stage MoE + dense draft speculative decoding
        p_mbase = _free_port()
        pr_mb = subprocess.Popen(
            [srv_bin, moe_path, "--port", str(p_mbase), "--ctx", "256", "--tail", "64",
             "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            _wait_health(p_mbase, pr_mb)
            mref1 = _chat(p_mbase, msg1, max_tokens=12, temperature=0.0)
            mref2 = _chat(p_mbase, msg2, max_tokens=12, temperature=0.0)
        finally:
            if pr_mb.poll() is None:
                pr_mb.terminate()
                pr_mb.wait(timeout=10)

        p_coord, p_w1, h_w1, p_w2, h_w2 = (_free_port() for _ in range(5))
        procs = []
        try:
            procs.append(subprocess.Popen(
                [srv_bin, moe_path, "--worker", "--layer-start", "4", "--layer-end", "6",
                 "--port", str(p_w2), "--health-port", str(h_w2), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            procs.append(subprocess.Popen(
                [srv_bin, moe_path, "--worker", "--layer-start", "2", "--layer-end", "4",
                 "--port", str(p_w1), "--health-port", str(h_w1), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            _wait_health(h_w1, procs[1])
            _wait_health(h_w2, procs[0])
            procs.append(subprocess.Popen(
                [srv_bin, moe_path, "--layer-start", "0", "--layer-end", "2",
                 "--peers", f"127.0.0.1:{p_w1},127.0.0.1:{p_w2}",
                 "--draft-model", draft_path, "--draft-k", "4",
                 "--port", str(p_coord), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            _wait_health(p_coord, procs[2])

            mgot1 = _chat(p_coord, msg1, max_tokens=12, temperature=0.0)
            mgot2 = _chat(p_coord, msg2, max_tokens=12, temperature=0.0)
            assert mgot1 == mref1, f"spec moe fabric turn1 mismatch: got={mgot1!r} ref={mref1!r}"
            assert mgot2 == mref2, f"spec moe fabric turn2 mismatch: got={mgot2!r} ref={mref2!r}"
            print("  speculative_decoding   dense_single=exact moe_3stage_fabric=exact PASS")
        except Exception:
            for idx, pr in enumerate(procs):
                pr.terminate()
                try:
                    _, err = pr.communicate(timeout=5)
                    sys.stderr.write(f"--- spec proc {idx} stderr ---\n{err.decode('utf-8', 'replace')}\n")
                except Exception:
                    pass
            raise
        finally:
            for pr in procs:
                if pr.poll() is None:
                    pr.terminate()
                    try:
                        pr.wait(timeout=5)
                    except Exception:
                        pr.kill()


def _rand_halves(r, n, scale):
    v = r.uniform(0.2, 1.0, n) * scale * r.choice([-1, 1], n)
    return v.astype("<f2").view(np.uint8).reshape(n, 2)


def _make_quant_weight(r, t, n_in, n_out):
    """Generates valid random block bytes [n_out, row_bytes] for any supported GGML K-quant/IQ4_XS."""
    # (block_bytes, elems_per_block)
    specs = {10: (84, 256), 11: (110, 256), 12: (144, 256), 13: (176, 256), 14: (210, 256), 23: (136, 256)}
    bsize, per = specs[t]
    n = (n_in // per) * n_out
    b = r.integers(0, 256, (n, bsize), dtype=np.uint8)
    if t == 10:  # Q2_K: d at 80..82, dmin at 82..84
        b[:, 80:82] = _rand_halves(r, n, 3e-3)
        b[:, 82:84] = _rand_halves(r, n, 3e-3)
    elif t == 11:  # Q3_K: d at 108..110
        b[:, 108:110] = _rand_halves(r, n, 3e-4)
    elif t in (12, 13):  # Q4_K / Q5_K: d at 0..2, dmin at 2..4
        b[:, 0:2] = _rand_halves(r, n, 3e-4)
        b[:, 2:4] = _rand_halves(r, n, 3e-4)
    elif t == 14:  # Q6_K: d at 208..210
        b[:, 208:210] = _rand_halves(r, n, 3e-4)
    elif t == 23:  # IQ4_XS: d at 0..2
        b[:, 0:2] = _rand_halves(r, n, 3e-5)
    return b.reshape(n_out, -1)


def test_extra_quants():
    """Verify Q2_K (10), Q3_K (11), Q5_K (13), and IQ4_XS (23) decode and prefill Vulkan kernels
    against gguf.quants.dequantize FP64 reference."""
    extra_types = {
        10: ("Q2_K", 84, 256),
        11: ("Q3_K", 110, 256),
        13: ("Q5_K", 176, 256),
        23: ("IQ4_XS", 136, 256),
    }
    offset = 64
    for t, (name, bsize, per) in extra_types.items():
        for kernel, n_in, n_out, n_rows in [
            ("mul_mm_dec", 512, 128, 1),
            ("mul_mm_dec", 768, 144, 8),
            ("mul_mm_pre", 512, 128, 17),
        ]:
            weight = _make_quant_weight(rng, t, n_in, n_out)
            w_ref = quants.dequantize(weight, GGMLQuantizationType(t)).astype(np.float64).reshape(n_out, n_in)
            x = rng.standard_normal((n_rows, n_in)).astype("<f4")
            ref = x.astype(np.float64) @ w_ref.T
            rows_shape = n_rows if kernel == "mul_mm_dec" else 1
            row_bytes = (n_in // per) * bsize
            with tempfile.TemporaryDirectory() as d:
                np.concatenate([np.full(offset, 0xFF, np.uint8), weight.ravel()]).tofile(os.path.join(d, "weight.bin"))
                x.tofile(os.path.join(d, "x.bin"))
                np.array([rows_shape, 16, 8, 128, offset, t, n_in, n_out, row_bytes, n_rows], "<u4").tofile(
                    os.path.join(d, "params.bin")
                )
                run_gate1(kernel, d)
                got = np.fromfile(os.path.join(d, "out.bin"), "<f4").reshape(n_rows, n_out)
            top = float(np.abs(ref).max())
            err = float(np.abs(got.astype(np.float64) - ref).max()) / top
            assert math.isfinite(err) and err < 1e-3, f"{kernel} {name} ({n_in}x{n_out}, n={n_rows}): rel_err={err}"
        print(f"  extra_quant_{name:6s}     dec(1,8) + pre(17) rel_err<1e-3 PASS")


def _write_quant_qwen3moe_gguf(path):
    """Synthesizes a 6-layer Q4_K/Q6_K qwen3moe GGUF with 8 experts, top-4 routing (so S2-MoE
    top-2 self-speculation has k_override=2 < 4) for testing resident GPU-routed 1-CB fused MoE,
    microbatched 3-GPU pipelined prefill, Prompt Lookup + S2-MoE self-spec, and shard-extract."""
    r = np.random.default_rng(77777)
    n_layers, n_embd, n_ff_exp = 6, 512, 256
    heads, kv_heads, head_dim = 8, 1, 128
    n_experts, n_experts_used = 8, 4
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim

    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    tokens = [b2u[b] for b in range(256)] + ["ab", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    types = [1] * 257 + [3, 3, 3]
    n_vocab = len(tokens)

    w = GGUFWriter(path, "qwen3moe")
    w.add_uint32("qwen3moe.block_count", n_layers)
    w.add_uint32("qwen3moe.embedding_length", n_embd)
    w.add_uint32("qwen3moe.feed_forward_length", n_ff_exp)
    w.add_uint32("qwen3moe.expert_feed_forward_length", n_ff_exp)
    w.add_uint32("qwen3moe.expert_count", n_experts)
    w.add_uint32("qwen3moe.expert_used_count", n_experts_used)
    w.add_uint32("qwen3moe.attention.head_count", heads)
    w.add_uint32("qwen3moe.attention.head_count_kv", kv_heads)
    w.add_uint32("qwen3moe.attention.key_length", head_dim)
    w.add_uint32("qwen3moe.context_length", 256)
    w.add_float32("qwen3moe.rope.freq_base", 10000000.0)
    w.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_array("tokenizer.ggml.merges", ["a b"])
    w.add_bool("tokenizer.ggml.add_bos_token", False)
    w.add_uint32("tokenizer.ggml.eos_token_id", 258)
    w.add_string("tokenizer.chat_template", "<|im_start|>")

    def f16(shape, scale=0.06):
        return (r.standard_normal(shape) * scale).astype(np.float16)

    def f32(shape, scale=0.1):
        return (r.standard_normal(shape) * scale).astype(np.float32)

    def f32_ones(n_len):
        return (1.0 + r.standard_normal((n_len,)) * 0.05).astype(np.float32)

    def q_tensor(name, shape, qtype, scale=0.06):
        n_exp, n_out, n_in = shape
        q = _make_quant_weight(r, int(qtype), n_in, n_exp * n_out).reshape(n_exp, n_out, -1)
        w.add_tensor(name, q, raw_dtype=qtype)

    w.add_tensor("token_embd.weight", _make_quant_weight(r, int(GGMLQuantizationType.Q3_K), n_embd, n_vocab), raw_dtype=GGMLQuantizationType.Q3_K)
    w.add_tensor("output_norm.weight", f32_ones(n_embd))
    w.add_tensor("output.weight", f16((n_vocab, n_embd), 0.25))
    for l in range(n_layers):
        p = f"blk.{l}."
        w.add_tensor(p + "attn_norm.weight", f32_ones(n_embd))
        w.add_tensor(p + "attn_q_norm.weight", f32_ones(head_dim))
        w.add_tensor(p + "attn_k_norm.weight", f32_ones(head_dim))
        w.add_tensor(p + "attn_q.weight", f16((q_dim, n_embd)))
        w.add_tensor(p + "attn_k.weight", f16((kv_dim, n_embd)))
        if l == 0:
            w.add_tensor(p + "attn_v.weight", _make_quant_weight(r, int(GGMLQuantizationType.Q5_K), n_embd, kv_dim), raw_dtype=GGMLQuantizationType.Q5_K)
        else:
            w.add_tensor(p + "attn_v.weight", f16((kv_dim, n_embd)))
        w.add_tensor(p + "attn_output.weight", f16((n_embd, q_dim)))
        w.add_tensor(p + "ffn_norm.weight", f32_ones(n_embd))
        w.add_tensor(p + "ffn_gate_inp.weight", f32((n_experts, n_embd), 0.3))
        # Mix Q4_K+Q5_K (layer 0), Q4_K+Q6_K (layers 1-3), and Q3_K+IQ4_XS (layers 4-5)
        if l == 0:
            q_tensor(p + "ffn_gate_exps.weight", (n_experts, n_ff_exp, n_embd), GGMLQuantizationType.Q4_K)
            q_tensor(p + "ffn_up_exps.weight", (n_experts, n_ff_exp, n_embd), GGMLQuantizationType.Q4_K)
            q_tensor(p + "ffn_down_exps.weight", (n_experts, n_embd, n_ff_exp), GGMLQuantizationType.Q5_K)
        elif l < 4:
            q_tensor(p + "ffn_gate_exps.weight", (n_experts, n_ff_exp, n_embd), GGMLQuantizationType.Q4_K)
            q_tensor(p + "ffn_up_exps.weight", (n_experts, n_ff_exp, n_embd), GGMLQuantizationType.Q4_K)
            q_tensor(p + "ffn_down_exps.weight", (n_experts, n_embd, n_ff_exp), GGMLQuantizationType.Q6_K)
        else:
            q_tensor(p + "ffn_gate_exps.weight", (n_experts, n_ff_exp, n_embd), GGMLQuantizationType.Q3_K)
            q_tensor(p + "ffn_up_exps.weight", (n_experts, n_ff_exp, n_embd), GGMLQuantizationType.Q3_K)
            q_tensor(p + "ffn_down_exps.weight", (n_experts, n_embd, n_ff_exp), GGMLQuantizationType.IQ4_XS)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_v04_moe_resident_spec_shard_e2e():
    """End-to-end parity test for v0.4.0:
    - blood_cpp shard-extract producing standalone trimmed shard GGUFs
    - 3-stage resident GPU-routed 1-CB fused MoE (L1 GTT + L2 host RAM split) on Q4_K/Q6_K/Q3_K/IQ4_XS
    - Microbatched 3-GPU pipelined prefill (> 32 tokens)
    - Zero-GTT Prompt Lookup Decoding (--spec-pld) + S2-MoE self-speculation (--spec-self-k 3 --spec-self-top 2)
    All must match single-node streaming MoE baseline token-for-token."""
    srv_bin = "./llama-blood-server"
    cli_bin = "./blood_cpp"
    if not os.path.exists(srv_bin) or not os.path.exists(cli_bin):
        print("  v04_moe_resident_spec_shard SKIP (missing binaries)")
        return

    msg_short = [{"role": "user", "content": "q4k fused moe parity"}]
    # > 80 tokens so microbatched 3-GPU pipelined prefill runs 3+ chunks across all stages
    msg_long = [{"role": "user", "content": ("alpha beta gamma delta epsilon zeta " * 3).strip()}]

    with tempfile.TemporaryDirectory() as d:
        full_path = os.path.join(d, "full_moe.gguf")
        _write_quant_qwen3moe_gguf(full_path)
        full_sz = os.path.getsize(full_path)

        # 1. Extract 3 trimmed standalone shard GGUFs using blood_cpp shard-extract
        sh0 = os.path.join(d, "shard0.gguf")
        sh1 = os.path.join(d, "shard1.gguf")
        sh2 = os.path.join(d, "shard2.gguf")
        for out_p, ls, le in [(sh0, "0", "2"), (sh1, "2", "4"), (sh2, "4", "6")]:
            r = subprocess.run([cli_bin, "shard-extract", full_path, out_p, ls, le], capture_output=True, text=True, timeout=60)
            assert r.returncode == 0, f"shard-extract {ls}..{le} failed: {r.stderr}"
            assert os.path.getsize(out_p) < full_sz * 0.55, f"shard {out_p} not trimmed: {os.path.getsize(out_p)} vs {full_sz}"

        # 2. Single-node streaming MoE baseline (--expert-cache-mb 1 forces streaming W-TinyLFU)
        p_base = _free_port()
        pr_base = subprocess.Popen(
            [srv_bin, full_path, "--port", str(p_base), "--ctx", "256", "--tail", "64",
             "--agents", "1", "--kv-q8", "--expert-cache-mb", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            _wait_health(p_base, pr_base)
            ref_short = _chat(p_base, msg_short, max_tokens=10, temperature=0.0)
            ref_long = _chat(p_base, msg_long, max_tokens=10, temperature=0.0)
            m_base = _metrics(p_base)
            assert "llamacpp:moe_resident 0" in m_base, f"expected streaming baseline:\n{m_base}"
        finally:
            if pr_base.poll() is None:
                pr_base.terminate()
                pr_base.wait(timeout=10)

        # 3. 3-stage resident GPU-routed 1-CB + PLD + S2-MoE self-spec on trimmed shard GGUFs
        # --expert-cache-mb 3 --expert-ram-mb 64 forces L1 GTT + L2 zero-copy host RAM split per stage
        p_coord, p_w1, h_w1, p_w2, h_w2 = (_free_port() for _ in range(5))
        procs = []
        try:
            procs.append(subprocess.Popen(
                [srv_bin, sh2, "--worker", "--layer-start", "4", "--layer-end", "6",
                 "--port", str(p_w2), "--health-port", str(h_w2), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "3", "--expert-ram-mb", "64",
                 "--start-sleeping"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            procs.append(subprocess.Popen(
                [srv_bin, sh1, "--worker", "--layer-start", "2", "--layer-end", "4",
                 "--port", str(p_w1), "--health-port", str(h_w1), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "3", "--expert-ram-mb", "64",
                 "--start-sleeping"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            _wait_health(h_w1, procs[1])
            _wait_health(h_w2, procs[0])
            procs.append(subprocess.Popen(
                [srv_bin, sh0, "--layer-start", "0", "--layer-end", "2",
                 "--peers", f"127.0.0.1:{p_w1},127.0.0.1:{p_w2}",
                 "--port", str(p_coord), "--ctx", "256", "--tail", "64",
                 "--agents", "1", "--kv-q8", "--expert-cache-mb", "3", "--expert-ram-mb", "64",
                 "--start-sleeping",
                 "--spec-pld", "--spec-pld-k", "4", "--spec-self-k", "3", "--spec-self-top", "2"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ))
            _wait_health(p_coord, procs[2])
            props0 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{p_coord}/props", timeout=10).read())
            assert props0.get("is_sleeping") is True, f"expected --start-sleeping true: {props0}"

            got_short = _chat(p_coord, msg_short, max_tokens=10, temperature=0.0)
            got_long = _chat(p_coord, msg_long, max_tokens=10, temperature=0.0)
            m_res = _metrics(p_coord)
            assert "llamacpp:moe_resident 1" in m_res, f"expected resident 1-CB:\n{m_res}"
            assert "llamacpp:speculative_drafted_total" in m_res, f"missing spec metrics:\n{m_res}"
            assert got_short == ref_short, f"v04 short mismatch: got={got_short!r} ref={ref_short!r}"
            assert got_long == ref_long, f"v04 long (microbatch PP) mismatch: got={got_long!r} ref={ref_long!r}"
            print("  v04_moe_resident_spec  shards=trimmed start_sleeping+wake=exact q3k_embed+q5k=exact PASS")
        except Exception:
            for idx, pr in enumerate(procs):
                pr.terminate()
                try:
                    _, err = pr.communicate(timeout=5)
                    sys.stderr.write(f"--- v04 proc {idx} stderr ---\n{err.decode('utf-8', 'replace')}\n")
                except Exception:
                    pass
            raise
        finally:
            for pr in procs:
                if pr.poll() is None:
                    pr.terminate()
                    try:
                        pr.wait(timeout=5)
                    except Exception:
                        pr.kill()


def main():
    print("Vulkan extras suite (Q8 KV + extra quants + BERT + Unigram + 3-stage fabric + MoE resident 1-CB + PLD/S2-MoE + shard-extract):")
    test_kv_q8()
    test_extra_quants()
    test_bert_kernels()
    test_bert_batch_kernels()
    test_unigram_tokenizer()
    test_fabric_pipeline_e2e()
    test_qwen3moe_fabric_e2e()
    test_speculative_decoding_e2e()
    test_v04_moe_resident_spec_shard_e2e()
    print("PASS")


if __name__ == "__main__":
    main()
