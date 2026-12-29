# Inkling2: what the engine must compute

This spec records what today's `server/` code computes at commit `161660ce`. It is not a class design. See [architecture.md](../architecture.md) for that.

Sources are written as `ALIAS:line`. Paths are relative to the repository root.

| Alias | Path |
|---|---|
| LD | server/src/inkling2/inkling2_loader.cpp |
| IN | server/src/inkling2/inkling2_internal.h |
| GR | server/src/inkling2/inkling2_graph.cpp |
| GI | server/src/inkling2/inkling2_graph.h |
| AP | server/src/inkling2/inkling2_attn_proj.cpp |
| GHL | server/src/inkling2/inkling2_graph_helpers.h |
| CH | server/src/inkling2/inkling2_cache.h |
| CA | server/src/inkling2/inkling2_cache.cpp |
| RH | server/src/inkling2/inkling2_chunk_ring.h |
| RC | server/src/inkling2/inkling2_chunk_ring.cpp |
| TG | server/src/inkling2/inkling2_2dsd_graph.cpp |
| TD | server/src/inkling2/inkling2_2dsd_draft.cpp |
| EH | server/src/inkling2/inkling2_2dsd_executor.h |
| EX | server/src/inkling2/inkling2_2dsd_executor.cpp |
| BE | server/src/inkling2/inkling2_backend.cpp |
| OPS | server/src/inkling2/ops/inkling2_ops.cpp |
| GH | new/deps/llama.cpp/ggml/include/ggml.h |
| CU | new/deps/llama.cpp/ggml/src/ggml-cuda/inkling2-ops.cu |
| FT | server/test/unit/test_inkling2_graph_fingerprint.cpp |
| SMH | server/test/unit/inkling2_synthetic_model.h |
| SM | server/test/unit/inkling2_synthetic_model.cpp |
| FPH | server/test/support/graph_fingerprint.h |
| FPC | server/test/support/graph_fingerprint.cpp |
| RBH | server/test/support/recording_backend.h |

"(from reading)" marks a claim about run-time behaviour that no fixture confirms. A fixture name such as `fused/decode_t1` means a file in `server/test/fixtures/inkling2_fingerprint/`.

Notation: `H` embedding width, `D` head width, `Hq` query heads, `Hk` key/value heads, `E` experts, `T` tokens (or tree rows) in one graph.

## 1. Metadata and schedule

### Keys

The architecture is `inkling2_loop` or `inkling2` (LD:426-434). Keys below carry the prefix `<arch>.` (LD:435), except the two tokenizer keys.

| Key | Type | Default | Controls | Source |
|---|---|---|---|---|
| block_count | u32 | 24 | physical layers | LD:437-465 |
| embedding_length | u32 | 2304 | H | LD:437-465 |
| attention.head_count | u32, or an array with one value per layer (the IQ3_S file has arrays; all values are equal) | 24 | Hq | LD:437-465 |
| attention.head_count_kv | u32 or array, as above | 8 | Hk | LD:437-465 |
| attention.key_length | u32 | 128 | D | LD:437-465 |
| expert_feed_forward_length | u32 | feed_forward_length, else 1152 | expert hidden width | LD:437-465 |
| expert_count | u32 | 128 | E | LD:437-465 |
| expert_used_count | u32 | 8 | routed experts | LD:437-465 |
| vocab_size | u32 | 201024 | padded vocabulary | LD:437-465 |
| vocab_size_unpadded | u32 | vocab_size | rows that can be sampled | LD:437-465 |
| attention.sliding_window | u32 | 1024 | SWA window | LD:437-465 |
| attention.sliding_window_pattern | bool array | required, one per physical layer | true = SWA layer, false = global | LD:481-487 |
| attention.relative_length | u32 | 16 | relative feature width `d_rel` | LD:437-465 |
| attention.relative_extent | u32 | 1024 | distances with their own bias | LD:437-465 |
| shortconv.l_cache | u32 | 4 | taps of the short convolution | LD:437-465 |
| attn_res.block_size | u32 | 6 | block length for AttnRes | LD:437-465 |
| attention.log_scale_floor | u32 | 8192 | start of clip log scaling | LD:437-465 |
| attention.log_scale_alpha | f32 | 0.1 | slope of clip log scaling | LD:437-465 |
| attention.layer_norm_rms_epsilon | f32 | 1e-6 | every RMS norm | LD:437-465 |
| attention.qk_clip | f32 | 22.62741661 | Q and K clip norm | LD:437-465 |
| attention.relative_clip | f32 | 8 | relative feature clip | LD:437-465 |
| activation.situ_beta | f32 | 4 | SITU gate | LD:437-465 |
| activation.situ_linear_beta | f32 | 25 | SITU linear bound | LD:437-465 |
| expert_weights_scale | f32 | 8 | router weight scale | LD:437-465 |
| final_logit_softcapping | f32 | 30 | logit soft cap | LD:437-465 |
| context_length | u32 | 262144 | trained context | LD:437-465 |
| tokenizer.ggml.eos_token_id | u32 | 200006 | end of sequence | LD:437-465 |
| tokenizer.ggml.eot_token_id | u32 | eos | end of turn | LD:437-465 |
| loop.start | u32 | 6 | first core layer | LD:467-479 |
| loop.end | u32 | 18 | one past the last core layer | LD:467-479 |
| loop.count | u32 | 3 | core passes | LD:467-479 |
| loop.gate_rank | u32 | 64 | controller rank | LD:467-479 |

A KV cache covers the convolution channels `sconv_channels = 2*Hk*D + 2*H` (LD:465).

The Default column is what `old` does with a missing key. `new` differs on purpose: every key is required, and a missing one is an error that names it. A default is a number of one model, so a file that lacks a key would run as that model and compute wrong results without a message. Only three keys are taken from a neighbour: `vocab_size_unpadded` from `vocab_size`, `tokenizer.ggml.eot_token_id` from `tokenizer.ggml.eos_token_id`, and `expert_feed_forward_length` from `feed_forward_length`. The loop keys are required in an `inkling2_loop` file.

`new` also refuses sizes that the kernels cannot run (`new/luci/inkling2/kernel_limits.h`): `shortconv.l_cache` other than 4, more than 7 blocks (`block_count` over `attn_res.block_size`, rounded up), `attention.relative_length` over 16, `expert_count` over 256, `expert_used_count` over 16 or over `expert_count`, and `vocab_size_unpadded` over `vocab_size`. Loading onto a GPU also refuses `attention.key_length` other than 128 and `attention.head_count` other than 3 times `attention.head_count_kv`: only the GPU kernels assert them, and the recorded graphs are of a model with narrower heads that the CPU builds.

### Schedule

- Visits = `n_phys + (passes-1) * (core_end - core_start)` (LD:472). With the defaults: 6 prelude + 3 × 12 core + 6 coda = 48.
- Each visit has a state slot. Pass 0 and non-core layers use slot = physical layer. Pass `p > 0` uses `n_phys + (p-1)*ncore + (layer - core_start)` (LD:490-510). Slots 24–47 therefore hold passes 1 and 2.
- Without a loop there is one pass over the physical layers (LD:506-509).
- Global state slots are the slots whose physical layer is not SWA (LD:512-520).
- The 2DSD tree stores K/V in planes: 1 plane for each prelude layer, `passes` planes for each core layer, `n_depths` planes for each coda layer (CA:193-195). With 3 passes and 3 depths this is 6 + 36 + 18 = 60 (from reading).

## 2. Tensors

### Names and shapes (ggml order, `ne0` first)

Model-wide: `token_embd.weight`, `token_embd_norm.weight`, `output.weight`, `output_norm.weight`, `output_res_query.weight` (LD:575-579).

Per layer `blk.N.` (LD:617-646; shapes IN:31-86):

| Tensor | Shape | Present |
|---|---|---|
| attn_q | [H, Hq*D] | all |
| attn_k, attn_v | [H, Hk*D] | all |
| attn_output | [Hq*D, H] | all |
| attn_gate | [H, Hq*D] | all |
| attn_q_clip | [D, Hq] | all |
| attn_sink_proj | [H, Hq] | all |
| attn_rel | [H, d_rel*Hq] | all |
| attn_rel_bias | [d_rel, rel_extent] | all |
| attn_rel_clip | [d_rel, Hq] | all |
| attn_k_conv, attn_v_conv | [4, Hk*D] | all |
| attn_post_conv, ffn_post_conv | [4, H] | all |
| attn_norm | [H] | SWA layers (LD:632) |
| attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm | [H] | global layers (LD:634-638) |
| attn_k_conv_proj, attn_v_conv_proj | [H, 4*Hk] | global layers |
| attn_res_query | [H, 1] SWA, [H, 3] global | layers > 0 (LD:640) |
| ffn_res_query, ffn_norm | [H] | all |
| ffn_gate_inp | [H, E] | all |
| exp_probs_b.bias | [E] | optional (LD:644) |
| ffn_gate_up_exps | [H, 2*n_ff, E] | all; first n_ff rows are the gate |
| ffn_down_exps | [n_ff, H, E] | all |

Core layers also have (LD:653-662; shapes IN:89-101):

| Tensor | Shape |
|---|---|
| loop_msg_query | [H, 4] (columns: Q, K, V, FFN) |
| loop_{q,k,v,ffn}_ctrl_down | [2*H, rank] |
| loop_{q,k,v,ffn}_ctrl_gain, _forget | [rank, H] |

### Transforms at load

| Result | Made from | Condition | Source |
|---|---|---|---|
| wqgrs | rows q, gate, rel, sink | gate, rel and sink have the type of attn_q | LD:702-705 |
| wqkvgrs | rows q, gate, rel, sink, k, v | SWA layer, wqgrs holds, and attn_k and attn_v have the same type | LD:707-710 |
| attn_qkv_norm [H, 3] | the three global input norms | global layer | LD:713-715 |
| wk_dyn | rows k, k_conv_proj | the two types are equal | LD:716-719 |
| wv_dyn | rows v, v_conv_proj | the two types are equal | LD:720-723 |
| ffn_gate_inp_q8 | Q8_0 copy of ffn_gate_inp | not F32_CTRL, source is F32, H % 32 = 0 | LD:725-728 |
| ctrl_down_f16, ctrl_gf | Q8_0 copy of down; Q8_0 concat of gain then forget | default | LD:739-742 |
| ctrl_gf only | F32 concat | LUCE_INKLING2_F32_CTRL | LD:732-735 |
| ctrl_down_qkv, ctrl_gf_qkv | stacks over Q, K, V; gf order g_q,f_q,g_k,f_k,g_v,f_v | core layers | LD:746-756 |

The field `ctrl_down_f16` holds Q8_0 data despite its name (LD:739).

### Fused and mixed paths

The fingerprint models differ only in tensor types (SM:79-86):

| Tensor | fused | mixed |
|---|---|---|
| attn_q, attn_k, attn_v | Q8_0 | Q8_0 |
| attn_gate | Q8_0 | Q4_0 |
| attn_rel | Q8_0 | F16 |
| attn_sink_proj | Q8_0 | F32 |
| attn_k_conv_proj, attn_v_conv_proj | Q8_0 | F16 |

So the conditions are per layer and follow the table above, not a model flag. The projections are (AP:11-81):

- SWA layer with no loop message and wqkvgrs: one `mul_mat`, split into q | gate | r | sink | k | v (AP:25-55).
- Otherwise Q, Gate, R, Sink come from wqgrs, or from four `mul_mat` (AP:57-67).
- Global layer with wk_dyn and wv_dyn: two `mul_mat`, each split into projection and dynamic taps (AP:72-76). Otherwise `mul_mat` with wk, wv, and for global layers with each conv_proj (AP:77-81).

Fixtures: `mixed/decode_t1` has 401 `MUL_MAT` nodes and `fused/decode_t1` has 201. Their Inkling2 sub-ops are the same.

The experts are IQ4_NL in the fingerprint models (SM:77). Embedding and output are Q8_0 there (SM:88-90).

With two devices, the second device holds a copy of all experts, not a part (LD:835-851). If that allocation fails, the load goes on without it (LD:857-862). The split share is `E * pct / 100` (LD:272-289). The output head is never split (LD:827-828).

## 3. One layer, step by step

`rms(x) = x / sqrt(mean(x²) + eps)`. `norm(x, w) = rms(x) * w` (GHL:16-25).

### 3.0 Embedding

`x = norm(token_embd[token], token_embd_norm)` (GR:127-128). This norm and that of layer 0 are the fused kernel 34, `RMS_NORM_BATCHED` (fixture `fused/decode_t1`).

### 3.1 Block AttnRes mix

Used for attention input, FFN input, loop messages and the final output.

States are the stored blocks in order, then the current stream. For state `s_i` and query `q` (CU:100-143):

```
r_i = rsqrt(mean(s_i²) + eps)
a   = softmax_i( r_i * dot(s_i, q) / sqrt(H) )
m   = Σ_i a_i * r_i * s_i
out = norm(m, w)   if a norm weight w is given, else m
```

A query with 3 columns gives 3 outputs; a norm of [H, 3] is applied per column.

Block rule: when a physical layer index is a multiple of 6, the attention input stream is pushed to `blocks`, and the attention residual is **not** added. The stream restarts from the attention output (GR:315-324). Layer 0 pushes the embedding.

### 3.2 Passes and loop messages

- Before core pass 0 the engine saves the stream (`prelude`) and the block list (GR:148-153).
- At the start of pass `p > 0`: `bank_out` = the stream after the previous pass. `bank` = the blocks that pass pushed, without its first one. The stream is reset to `prelude` and the block list to the prelude blocks (GR:155-161). `bank` is empty if that pass pushed at most one block (no core layer starts one). `old` clamps the count to 0 in the wavefront (GR:1208) but builds an invalid range in decode (GR:156).
- Each core visit with `p > 0` builds 4 messages: the AttnRes mix of states `bank..., bank_out` with the query columns of `loop_msg_query`, without norm (GR:177-189). With the defaults the states are the pass's layer-12 input and the pass output (from reading).

### 3.3 Loop controller

For a stream `x` and a message `m` (CU:587-802):

```
z       = concat( rms(x), rms(m) )            # 2H
g       = down @ z                            # rank
[gn|fg] = gf @ g                              # 2H: gain first, then forget
y       = x - tanh(fg) * x + tanh(gn) * m
out     = norm(y, w)
```

### 3.4 Attention input

| Case | Input | Source |
|---|---|---|
| layer 0 | norm(x, attn_norm) | GR:196-199 |
| SWA, no message | AttnRes mix with attn_norm; same for Q, K, V | GR:200-204 |
| global, no message | AttnRes mix with 3 queries and attn_qkv_norm | GR:205-213 |
| message present | AttnRes mix without norm, then one controller each for Q, K, V with the Q, K, V messages; norm is attn_norm or attn_qkv_norm | GR:214-243 |

### 3.5 Projections and clipping

Projections as in section 2. The clip norm per head vector `v` (CU:1005-1050):

```
tau(pos) = 1 + alpha * ln((pos+1)/floor)   if (pos+1)/floor > 1, else 1
clip(v)  = v * min(1, thr / (||v|| + eps)) * tau
```

`tau` applies only to global layers (GR:255-259).

- Q: multiply by `attn_q_clip`, then `clip` with `qk_clip`.
- R (relative features): multiply by `attn_rel_clip`, then `clip` with `relative_clip`.

### 3.6 Short convolution on K and V, and KV write

Each channel keeps 3 earlier inputs `h0, h1, h2` (oldest first). `w0..w3` are the static taps (CU:826-862):

```
acc = w0*h0 + w1*h1 + w2*h2 + w3*cur
if dynamic taps d0..d3 (one set per head and token):
    acc += d0*cur + d1*h2 + d2*h1 + d3*h0
out = (cur + acc) * scale      # scale = 1/3 with dynamic taps, else 1/sqrt(5)
out += addend                  # optional residual, after scaling
state := the last 3 raw inputs
```

Global layers have dynamic taps (the conv_proj outputs). SWA layers do not.

Channel blocks in the state: K `[0, Hk*D)`, V `[Hk*D, 2*Hk*D)`, attention post-conv `[2*Hk*D, +H)`, FFN post-conv `[2*Hk*D+H, +H)` (GR:302-324, GR:435).

The KV write then stores (CU:1057-1142):

```
K = conv_k * min(1, qk_clip / (||conv_k|| + eps))     # per head, no tau
V = conv_v / sqrt(mean(conv_v²) + eps)                # per head
slot = pos % cap (SWA)  |  pos (global)
```

A Q8_0 cache stores, for each 32 values, an F16 scale `amax/127` and int8 values. Write modes: 0 keeps no state, 1 updates it in place, 2 writes one state per token into the ring (GH:3315).

### 3.7 Attention

For query head `h`, KV head `h / 3` (CU:1789-1814). Heads must satisfy `D = 128` and `Hq = 3*Hk` in this kernel (CU:5502).

```
rt[d][h]    = Σ_j rel_bias[j, d] * r[j, h] - sink[h]     for d < rel_extent
rt[extent][h] = -sink[h]
score(k)    = dot(q/sqrt(D), K_k) + rt[ min(q_pos - k, extent) ]
keys        : written positions k <= q_pos, and q_pos - k < window for SWA
p           = softmax over the keys and one extra entry with score 0 and value 0
attn        = (Σ_k p_k V_k) * sigmoid(gate)
out         = attn_output @ attn
```

Sources: relative table CU:4028-4119, attention CU:1771-1933, scale CU:5500-5560 and the kernel.

With KV split over two devices, each device returns a partial `[o(D), max, sum]`, and `split_combine` merges them: `(la*sa*oa + lb*sb*ob) / (la*sa + lb*sb)` with `sa = exp(ma - max)`, then the gate (CU:2350-2378, GR:269-292). Split-KV is for global layers, without 2DSD, with a second device (CA:117-155).

### 3.8 After attention

`x' = sconv(out, attn_post_conv)`. At a block start this replaces the stream. Otherwise the attention input stream is added (GR:315-324).

### 3.9 FFN input

`y = AttnRes mix of (blocks, x') with ffn_res_query and ffn_norm` (GR:329-332). With a message: mix without norm, then the FFN controller with `norm = ffn_norm` (GR:333-351).

### 3.10 Router and experts

```
logit = ffn_gate_inp @ y
score = sigmoid(logit) + exp_probs_b          # selection only; ties: smaller id
S     = the 8 highest scores
w_e   = sigmoid(logit_e) * 8 / max( Σ_{f∈S} sigmoid(logit_f), 1e-20 )
[g|u] = gate_up[e] @ y
act   = beta*tanh(g/beta)*sigmoid(g) * lin_beta*tanh(u/lin_beta)
moe   = Σ_{e∈S} w_e * down[e] @ act
```

Sources: CU:2420-2495 (top-k and weights), CU:2380-2418 (SITU; if `lin_beta <= 0` the second factor is `u`), CU:2828-2870 (sum).

### 3.11 Layer output

`x = sconv(moe, ffn_post_conv) + x'` (GR:446-456).

### 3.12 Head

```
out_norm = AttnRes mix of (blocks, x) with output_res_query and output_norm
logits   = output @ out_norm
logits   = 30 * tanh(logits / 30)     # first vocab_unpadded rows
greedy   = argmax
```

Nodes are expanded in this order: taps, logits, greedy (fixture `fused/decode_t1`). Sources: GR:461-503, CU:2493-2508. In a prefill graph (not verify, T > 1) only the last token goes through the head (GR:478-481).

For sampling, a second graph returns per row 516 int32 words: count, max, the full softmax denominator Z, one unused word, and up to 256 (logit, token) pairs with `logit >= max - 12*temp` (GR:668-701, server/src/inkling2/inkling2_top_cands.h:22-26). Fixture `fused/decode_t1_top_cands` graph 1 has one node over the logits; its parameter is the temperature (0.8 there).

### 3.13 Fused ops and the choice by T

Graph builders pick kernels from T. There are six places that build a layer.

| Place | Controller down | Controller gf and norm | Router | K/V conv and write | Expert sum and FFN conv |
|---|---|---|---|---|---|
| 1 Target forward (GR:81-561) | `fused_loop_ctrl_pre_down` if Q8_0, T ≤ 16, H%32=0; else `ctrl_pre` + `mul_mat` (GR:227-229, 341-343) | `fused_loop_ctrl_gf_blend` + `rms_norm_batched` if Q8_0, rank 64, T ≤ 16; else `mul_mat` + `ctrl_post` (GR:230-239, 345-351) | `fused_router_q8_topk` if Q8_0 router and T ≤ 16; else `mul_mat` + topk ids/wts (GR:359, 369-385) | SWA, no dyn, T ≤ 8: `fused_sconv_kv_write_kv`; else two `sconv_kv_write` (GR:293-313) | T = 1 with fused router: `fused_moe_masked_sum_sconv_add`; else `moe_masked_sum` (fused router) or `ds4_moe_fused_combine_shared`, then `sconv_add` (GR:363, 446-456) |
| 2 Wavefront prelude and coda (GR:807-876) | no controller | no controller | `mul_mat` + topk | two `sconv_kv_write` | `ds4` combine + `sconv_add` |
| 3 Wavefront core (GR:955-1228) | plain `ctrl_pre` + `mul_mat` at any T (GR:1071-1083, 1145-1150) | plain | `mul_mat` on the streams joined (GR:1155-1158) | two `sconv_kv_write` per stream | `ds4` combine + `sconv_add` |
| 4 Tree prefill (TG:226-260) | plain (TG:126-132) | plain | `mul_mat` + topk (TG:178-192) | two `sconv_kv_write` (TG:194-224) | `ds4` combine |
| 5 Tree node (TG:316-447) | Q/K/V: fused if Q8_0 and rows ≤ 32 (TG:126-128). FFN: fused if `ctrl_down` (the file tensor) is Q8_0 and rows ≤ 32 (TG:165-171) | always `mul_mat` + `ctrl_post` (TG:129-132) | always `fused_router_q8_topk` (TG:394-443) | SWA: `tree_sconv_kv_write_kv`; global: two `tree_sconv_kv_write` | `fused_moe_masked_sum_tree_sconv_add` (TG:427, 443) |
| 6 Tree wavefront core (TG:924-1231) | plain | plain | `mul_mat` + topk | two `sconv_kv_write` | `ds4` combine |

All places use `fused_clip_qr_rel_table` for clipping and the relative table, then `attn_rel` (`tree_attn_rel` in place 5). The builders of the op nodes are in OPS:28-303.

Kernels also branch on T at run time: the sconv kernel at T > 8 (CU:5356) and the attention kernel at T > 16 (CU:5507).

Fixtures (sub-op counts): `fused/prefill_t4` uses `fused_sconv_kv_write_kv` 40 times (the 40 SWA visits). `fused/prefill_t12` uses none, but keeps the fused router and controllers (48 each). `fused/prefill_t24` uses no fused router or controller. FT:428-454 checks that these three differ.

The FFN controller in the tree is not fused in `fused/2dsd_advance_nodes` (12 `ctrl_pre` nodes beside 12 fused `pre_down` in the core graph), because the file's `ctrl_down` is F32 there.

### 3.14 Picking the next token

This section records behaviour. Which class does it in `new/` is an open decision.

**Greedy.** "Greedy" means exact argmax: temperature ≤ 0, repetition penalty ≤ 1, no frequency or presence penalty, no grammar (server/src/common/sampler.cpp:27-29, 337-339). The token is the device argmax of the soft-capped logits (GR:498-503; BE:968, 1078, 1186). If the prefill returned no device argmax, the first token comes from the full row (BE:968).

**Sampling.** History for penalties is the prompt plus all emitted tokens (BE:920, 958). The seed is the request seed, else random (server/src/common/sampler.h:77-81).

The first token after prefill always comes from the full logits row (BE:968). Later tokens use GPU top candidates when temperature > 0, no penalty and no grammar (BE:837-840).

**GPU candidates** (CU:4388-4495, GR:668-701): row maximum `M`, `Z = Σ exp((x-M)/temp)` over the vocabulary, the count and the (logit, token) pairs with `x ≥ M - 12*temp`, stored if at most 256. The temperature floor here is 1e-6. The graph runs only for a persistent workspace (GR:668-701).

Host side (server/src/inkling2/inkling2_top_cands.h:33-104):

1. Sort by logit descending, then id ascending.
2. `n = min(top_k, count)`, or `count` without top_k. Weights `exp((x-M)/temp)`; `S` = their sum.
3. With top_p: find the shortest prefix reaching `top_p * mass`. With top_k ≤ count, mass = `S`. With top_k > count, mass lies between `S` and `min(Z, S + (top_k-count)*e^-12)`; both bounds must give the same length. Without top_k, mass = `Z`. If no prefix reaches it, keep all `n` only if `S ≥ 0.9995 Z`.
4. Without top_p and without a known top_k set: use the candidates only if `S ≥ 0.9995 Z`.
5. Draw with one uniform number in `[0, sum of kept weights)`, in sorted order (BE:930-939).

**Fall back to the full row** when: count is 0 or over 256, `Z` is not finite and positive, step 3 or 4 cannot decide (the host function returns false), or no candidate output exists. Only that one row is read (BE:941-949).

**Full sampler chain** (server/src/common/sampler.cpp:240-335, 417-448):

1. Greedy without penalties: argmax, ties to the lowest id.
2. Else draw one uniform number if temperature > 0.
3. Penalties over the last `rep_window` (256) history tokens: repetition (`l/p` if `l > 0`, else `l*p`), then `l -= freq*count`, `l -= presence` (server/src/common/sampler.cpp:135-168).
4. Temperature ≤ 0: argmax.
5. top_k: keep the best `k` (logit descending, id ascending).
6. Softmax with temperature (floor 1e-3).
7. top_p: keep the shortest most-probable prefix reaching `p`.
8. Draw by walking the cumulative sum.
9. Grammar: if the grammar rejects the token, mask the logits to allowed tokens and run the chain again (server/src/common/sampler.cpp:423-447).

Some configs without top_k can run steps 3–8 on the GPU sampler if it is built in; it uses the same uniform number (server/src/common/sampler.cpp:204-236).

The candidate path and the full chain differ in draw order without top_k/top_p and in the temperature floor. The same seed can give a different token on the two paths (from reading).

A thinking budget can replace the chosen token when it is committed (BE:954-965).

## 4. State

Per state slot (48), in a linear workspace (CA:294-327; CH:195-245):

| Tensor | Shape | Type |
|---|---|---|
| k_cache, v_cache | [D, cap, Hk] | Q8_0 by default, or F16 (CA:96-97) |
| conv_state | [3, sconv_channels] | F32 |
| conv_ring | [3, sconv_channels, 8] | F32 |

**`max_ctx`** (BE:138-215), computed at first load and reused on reload:

```
want = configured max_ctx, else min(context_length, 65536), else 32768
if fit is on:
    g     = global_slots × 2 × Hk × row_bytes(kv_type, D)     # bytes per token; 2DSD adds 2 to global_slots
    d     = draft_layers × 2 × draft_Hk × draft_D × 2          # DSpark or 2DSD drafter, F16
    ft    = free target memory - 4.5 GiB - resident prefill drafter     (floor 0)
    fe    = free second-device memory - 4.5 GiB - resident prefill drafter  (floor 0)
    one device, or 2DSD:  fit = min(want, ft / (g + d + per-token prefill drafter))
    two devices:          fit = min(want, (ft + max(0, fe - 256g)) / total per token)
                          fit = min(fit, (ft - max(4096g, ft/4)) / target-only per token)
    want  = max(4096, floor(fit/256) × 256)
max_ctx = max(2048, want)                                      (CA:96)
```

The "prefill drafter" terms are non-zero only when a PFlash drafter shares that device. A request is rejected if `prompt + n_gen > max_ctx` (BE:653-656).

Split-KV (two devices, not 2DSD) is decided at cache creation (CA:117-155): if `max_ctx × g` does not fit in `free - (4.5 GiB + DSpark KV + PFlash)`, the target keeps `floor(max(4096, budget/g)/256)×256` tokens (at most `max_ctx`) and the second device the rest.

Ring sizes:

- SWA capacity = `window + max(max_chunk, 1536) + 8` (CA:99). Slot = `pos % cap`.
- Global capacity = `max_ctx`, or the local part with split-KV (CA:294-327).

The tree layout stores 48 of the 60 planes' worth of linear state: the 48 linear slots are views into the tree's prefix planes; a slot maps to plane 0 for prelude layers, to its pass for core layers, and to the last depth for coda layers (CA:245-261). The 2DSD workspace has no conv ring (CA:244).

Tree state (CH:151-193; CA:159-261), `P` = planes of the layer, `S = 129` node slots (CA:166):

| Tensor | Shape |
|---|---|
| prefix_k/v per layer | [D, cap, Hk, P] |
| tree_k/v per layer | [D, S, Hk, P] |
| prefix_conv | [3, ch, P] |
| tree_conv | [ch, S, P] |
| pre_blocks, pre_partial, pre_tap | [H, S] |
| core_blocks, core_partial, core_taps | [H, S*3] |
| node_features | [5H, S*3], F16 |
| draft_k/v per drafter layer | [128, max_ctx+256, 8], F16 |

Slot 128 is scratch for padding rows (TG:658-747).

Going back after rejected tokens:

- A verify graph writes the conv state of every token into `conv_ring` and leaves `conv_state` unchanged (GR:172-174, write mode 2).
- The rollback graph runs `conv_state = conv_ring[slot][retained-1]` for all 48 slots, and sets the position to `pos0 + retained` (GR:1398-1431). Fixture `fused/verify_t4` graph 1: 48 `state_restore` nodes.
- K/V entries of rejected tokens stay in place. They are beyond the position and are overwritten later (from reading).

`conv_state` is valid only at the current position: it has no history. To go back within the last verify, use `conv_ring`, which holds up to 8 states. An SWA KV ring overwrites positions older than its capacity. `last_taps` holds the taps of the last committed token only (GR:1449-1462).

A reset zeroes conv states, tree pools and last_taps, but not K/V and not `conv_ring` (CA:359-392).

## 5. Chunked prefill and wavefront prefill

The server's default chunk is 1024 for a 3-pass loop, else 512 (BE:126-128).

Chunked prefill runs all 48 visits over one chunk, then the next (BE:877-910).

### Linear wavefront

Used when: 3-pass loop, chunk ≥ 32, tokens ≥ 2 chunks (GR:737-739); the server also needs no pending snapshot split, and caps the chunk at `swa_cap - window` (BE:851-859).

With `M` chunks, step `s = 0 .. M+1` runs (GR:879-1396):

| Stage | Work | Chunk |
|---|---|---|
| 1 | prelude, layers 0–5 | s |
| 2 | core, one graph; up to 3 streams, pass 2, then 1, then 0 | s - pass |
| 3 | coda, layers 18–23 and output | s - 2 |

After each stage-3 graph the DSpark taps are committed for that chunk (GR:1369-1371). The last chunk runs the head on its last token (GR:1349-1358). Conv state is updated in place; each pass has its own slots.

Between stages, each of 3 ring slots holds F32 [H, len] tensors: prelude output, current stream, 4 blocks, 2 bank entries, 3 taps (RH:31-43, RC:23-46). A slot is reallocated only when the chunk length changes (RH:127-134).

In stage 2 the streams share `mul_mat` for projections, `wo` and router (GR:1088-1158). The graph is cached only with 3 full streams (GR:968); stage 1 and 3 graphs are cached for full chunks (GR:881-952, 1293-1391). HIP graphs are disabled for these (GR:748).

Short tail: the last chunk is shorter (server/src/common/graph/chunk_plan.h:22-44). Its graphs are built for its length. Fixture `fused/wavefront_short_tail` (5×64+20 tokens) has the same graph sequence and node counts as `fused/wavefront_6streams`.

### Tree prefill (2DSD)

- Chunked (TG:812-921): one graph. Prelude on plane 0; core pass `p` on plane `p`; coda on plane 2, then each coda layer's plane is cloned to planes 0 and 1. The tail part also fills drafter K/V (TG:267-298). The last chunk returns the greedy token; earlier chunks only build `out_norm`.
- Wavefront (TG:924-1231): same three stages. Falls back to chunked if tokens ≤ chunk or passes ≠ 3 (TG:934-936). The coda stage runs only for the chunk that finished pass 2.
- The server raises the chunk to at least 1024 if tokens ≥ 2048 and `swa_cap >= 2048` (BE:734-736).

## 6. Drafters

### 6.1 DSpark

Weights: `mtp.safetensors` next to the GGUF, or a configured path (BE:60-80). Fixed: 3 layers, block 8, `n_ff` 9216, Markov rank 256, window 1024, RoPE base 1e6 (IN:105-155). Attention widths come from the target (LD:1211-1597). Tensors may be BF16, F16 or F32 (LD:1093-1099); linear weights become Q8_0 (LD:1307).

| Tensor | Use |
|---|---|
| fuse_weight [4,4] | softmax per row; rows 0–2 mix taps per layer, row 3 for the Markov head (LD:1430-1440) |
| mask_embed, norm | block filler, final norm (LD:1442-1445) |
| layers.i.{dflare_norm, input_layernorm, post_attention_layernorm} | norms |
| self_attn.{q_norm, k_norm, k_norm_ctx} | head norms |
| self_attn.{q,k,v}_proj | stacked as one matrix (LD:1463-1469) |
| self_attn.{k,v}_proj_ctx | stacked, for target context (LD:1472-1475) |
| self_attn.o_proj, mlp.{gate,up,down}_proj | gate and up stacked (LD:1481-1484) |
| markov_head.{dflare_norm, markov_w1, rnn_proj.weight/bias, hidden_out.weight/bias} | Markov RNN |

The loader splits `rnn_proj.weight` into a step part (first 2·256 columns, F16) and a context part (rest, Q8_0) (LD:1501-1512). It folds `hidden_out` into the output matrix: `fold_w = output @ hidden_out.weight^T` (Q8_0), `fold_b = output @ hidden_out.bias` (LD:1517-1565).

**Taps.** The inputs of visits 5, 23 and 41, and `out_norm`, packed as [H, 4, T] (GR:163-170, 465-475).

**Context commit** (GR:1436-1546), for each retained token and drafter layer `i`:

```
c   = norm( Σ_t fuse[i][t] * tap_t , dflare_norm_i )
k,v = wkv_ctx @ c
K   = RoPE( norm(k per head, k_norm_ctx), pos )
V   = v                                     # no norm
```

Stored F16, capacity `max_ctx + 8 + 16` (CA:329-346). The last retained token's taps are kept as `last_taps`.

**Draft** (GR:1561-1733), block of 8 positions `pos .. pos+7`, anchor at `pos`:

```
x = [ norm(embed(anchor), token_embd_norm), mask_embed × 7 ]
for each layer:
    n = rms(x)*input_norm; q,k,v = wqkv @ n
    q,k = RoPE(head-norm(q,k))
    write K,V at pos.. into the drafter cache
    x += o_proj @ attention(q, context + block)     # scale 1/sqrt(D); layers 0 and 2 see only the last 1024
    n = rms(x)*post_norm; x += down @ swiglu(gate_up @ n)
h    = rms(x)*norm ; h_spec = columns 1..n_spec
base = output @ h_spec            # Q4_0 copy of output if output is Q8_0 (LD:1222, 1417)
f    = norm( Σ_t fuse[3][t]*last_taps_t , markov dflare_norm )
ctx  = rnn_ctx_proj @ [h_spec; f] + bias          # 3·256 per step
prev = anchor; state = 0
for i in steps:
    (g,c,o)  = step_proj @ [state; markov_w1[prev]] + ctx_i
    state    = sigmoid(g)*state + (1-sigmoid(g))*tanh(c)
    latent   = tanh(o)
    prev     = argmax_v( base_i[v] + fold_w[v]·latent + fold_b[v] )   # ties: smaller id
```

Every intermediate of the RNN step and the score are rounded to BF16 (CU:3945-4001, CU:2872-2987). The attention masks are built on the device (CU:4004-4022). The cache span is bucketed to 512, 2048 or 8192 steps (GR:1579-1583). Fixture `fused/dspark_draft_commit_taps`: graph 0 is the draft, graph 1 the commit.

**Verification** (BE:1053-1112). One step:

1. `n_d = width - 1` drafts for the last chosen token `next` (not yet fed to the target).
2. Target `verify` forward on `[next, drafts]`, at most 8 tokens (CH:23-28).
3. For row `i = 0 .. n_d`: `t_i` = device argmax (greedy), or a sample from row `i` by section 3.14 (sampling). Commit `t_i`.
4. If commit says stop: accepted = `i`, end. Else if `i < n_d` and `t_i == draft_i`: accepted, go on. Else `t_i` is the new `next`, end. Row `n_d` is the bonus after all drafts.
5. `retained = accepted + 1`. Roll back (section 4). Commit the DSpark taps of the retained tokens. Position += `retained`.

Greedy and sampling use the same rule: the draft is accepted when it equals the token the target picks. Sampling draws from the target's row only; there is no probabilistic rejection against drafter probabilities. Rows are sampled in order, and only rows that are examined use random numbers.

A step with width 1, or a failed or empty draft, is a plain one-token decode (BE:1166-1187).

### 6.2 2DSD

See [inkling2-2dsd.md](inkling2-2dsd.md): files, tree layer, drafter layer, advance and commit, executor and request flow.

### 6.3 DSpark verify width

`max_vw = min(8, block_size)` with DSpark, else 1. The configured width (0 = auto, 1 = off, 2..max_vw = fixed) can be replaced by LUCE_INKLING2_VERIFY_WIDTH when in 1..max_vw (BE:658-665). DSpark is used if loaded, width ≠ 1, single-token decode not forced and `n_gen > 2` (BE:666).

Each step (BE:994-1006):

```
limit = min(max_vw, n_gen - emitted, max_ctx - pos)
fixed:    width = min(configured, limit)
adaptive: width = controller(limit), then the single-token guard below
otherwise: width = limit
```

Adaptive = width not fixed and LUCE_INKLING2_ADAPTIVE_VW not 0 (BE:674-677). `long` below means a context of at least 8192 tokens.

**Controller state** (server/src/common/adaptive_spec_width.h:163-189, 693-709; abbreviated ASW):

| State | Initial | Updated |
|---|---|---|
| s[d], prefix survival of depth d = 1..max_vw-1 | 0.75 | each draft step |
| accepted-drafts average `ea` | 2.0 | each draft step |
| last step clean | false | each draft step |
| step cost per width, sample count, last timed step | none | each draft step |

It lives in the backend across requests. It is rebuilt if `max_vw`, two-device mode or the long/short class of the prompt changes (BE:698-707).

**Choice** (ASW:288-345):

```
for w = 2..limit:
    E(w) = 1 + Σ_{d=1}^{w-1} s[d]
    u(w) = E(w) / cost(w)            # skipped if cost(w) is unknown
best = w with the largest u           # ties: the smaller w
if last step clean and best < limit and u(best+1) >= u(best) * 0.97: best += 1
if no w had a cost: best = min(limit, clamp(round(ea)+1, 2, max_vw))
```

The result for `limit <= 1` is `limit`.

**Update** after a draft step, with `offered = 1 + n_d` rows and `a = accepted` drafts (ASW:356-456):

```
clean = a >= n_d
for d = 1..max_vw-1:
    d <= n_d:            sample = 1 if a >= d else 0
    else, not clean:     sample = 0
    else, d == n_d + 1:  sample = clamp(s[n_d]² / s[n_d-1], 0, s[n_d])     # s[0] = 1, values before this update
    else:                unchanged
    s[d] = 0.8*s[d] + 0.2*sample
ea = min(max_vw-1, ea+1) if clean else 0.75*ea + 0.25*a
```

**Costs** are in milliseconds, step start to after rollback and tap commit (BE:1120-1123). Seeds give only the curve shape, indexed by width 1..8 (BE:678-697):

| Case | Widths 1..8 |
|---|---|
| long context | 18, 23, 27, 31.5, 37.5, 44.5, 52.5, 61.5 |
| short, two devices without all experts on target | 11.5, 15, 17, 19, 22, 23.5, 27, 30.5 |
| short, else | 11.8, 14.2, 16.2, 18.2, 20.2, 22.2, 24.2, 26.2 |

Cost tracking (ASW:559-646):

- A width's first 4 samples are ignored. A width is **trusted** after 4 more.
- Each later sample is capped at 1.25 × the current price (its trusted mean, or its scaled seed). The mean moves by `(sample - mean) / min(live, 16)`; the first live sample is the mean.
- Scaled seed = `seed(w) × mean(o) / seed(o)` for the nearest trusted width `o` (narrower on a tie), else the seed.
- cost(w): no sample yet: scaled seed, but no more than the mean of the widest trusted width below. Not trusted: scaled seed. Trusted: the mean; if not timed for 64 steps, no more than the scaled seed (and its mean restarts at the next sample).

Costs are saved per device mode and context class (< 2048, < 8192, < 32768, more) at the end of a request with draft steps, by prompt length (BE:1190-1194, ASW:717-746). A request loads them only if the same mode and class were saved, else starts with none (BE:708-714).

**Single-token guard** (BE:1007-1027), only when the controller asks for width ≥ 2. It keeps a second survival average `g[d]` (start 0.75 each request, rate 0.2; deeper depths decay to 0 after a rejection, else unchanged; BE:1124-1131):

1. If a cooldown is running: count it down and use width 1. When it ends, set a probe guard of 2 (long) or 4 steps.
2. Else if a probe guard is running: count it down, keep the width.
3. Else after at least 8 draft steps: `E(w) = 1 + Σ_{d<w} min(g[1..d])`, `spec = max_w E(w)/cost(w)` (measured mean, else seed). `ar = 1 / single-token time`. If `spec < ar × 0.98` (long) or `× 0.90` (short): width 1, cooldown 15 (long) or 8.

The position of this step sets long/short here. Single-token time is an average (rate 0.2) of samples under 100 ms, per mode and class; before any sample it is 18 ms (long) or 11.8 ms (BE:997-1001, 1178-1184).

**Draft graph size** (BE:1043-1047): adaptive uses buckets 1, 3, max_vw-1 by draft count; fixed uses its own count.

**Two-device guard** (BE:1133-1152): from the third draft step, while split is on and the target holds all experts, and for steps under 120 ms: if two steps in a row take more than `max(30, 1.45 × fastest)` ms, split is turned off for the rest of the request.

## 7. Recorded graphs

### Format

The test loads a synthetic model on a backend that records instead of computing (FT:3-12, RBH:3-10). Tensor reads return zeros.

Graph file `<variant>/<scenario>.txt` (FPH:3-33):

```
graph <index> leafs <n> nodes <n>
L<i> <name> <type> <ne0>,<ne1>,<ne2>,<ne3>
N<i> <op> p=<op_params> <type> ne=.. nb=.. offs=.. vs=<ref> src=<ref>,...
```

- Leafs first, then nodes, in ggml graph order. Names are percent-encoded; unnamed leafs are `leaf_<n>`.
- `op_params` are 32-bit words in hex, trailing zeros removed. For `INKLING2_OP` the first word is the sub-op (GH:3241-3288).
- Comparison is byte for byte.

Values file `<scenario>.values.txt` (RBH:12-30): per block `uploads <n> graph <index>`, then `U<j> <ref> <name> off= size= fnv=<FNV-1a 64>`. Only `set_tensor` uploads are recorded.

Model (SMH:40-58): H 128, Hq 4, Hk 2, D 32, n_ff 64, E 8 with 2 used, vocabulary 1024 (1088 padded), 2DSD n_ff 256. Topology is the real one. Global layers are 5, 11, 17, 23 (SM:22-25), so 8 of the 48 slots are global. Cache: max_ctx 2048, max chunk 512, Q8_0, one device (FT:71-97). `D = 32` and `Hq = 2*Hk` do not meet the `D = 128` and `Hq = 3*Hk` assertions of the attention kernel; this is harmless because nothing is computed.

The test sets no environment switch itself; fixtures assume all defaults (from reading).

### Scenarios

32 scenarios: 20 fused, 12 mixed (FT:177-398). Set-up calls are not recorded. Node counts are fused, then mixed. "DSpark commit" is the 45-node tap commit graph.

| Scenario | Set-up and call | Graphs: fused | Mixed |
|---|---|---|---|
| prefill_t512_pos0 (F, M) | 512 tokens at 0 | forward 1672; DSpark commit 45 | 1608; 45 |
| prefill_t512_pos11 (F, M) | 512 tokens at 11; same graph, other uploads | 1672; 45 | 1608; 45 |
| decode_t1 (F, M) | 512 prefill; 1 token | forward 1607; commit 45 | 1543; 45 |
| verify_t4 (F, M) | 512 prefill; verify 4; rollback | verify forward 1655; rollback 48 | 1591; 48 |
| prefill_t4 (F) | 512 prefill; 4 tokens | 1656; 45 | – |
| prefill_t12 (F) | 512 prefill; 12 tokens | 1696; 45 | – |
| prefill_t24 (F) | 512 prefill; 24 tokens | 1672; 45 | – |
| decode_t1_top_cands (F) | decode with temp 0.8 | forward 1607; top candidates 1; commit 45 | – |
| dspark_draft_commit_taps (F) | 7-token draft; unrecorded verify and rollback; commit 3 taps | draft 171; commit 45 | – |
| wavefront_2streams (F, M) | 2 × 64 tokens | list A | list A' |
| wavefront_3streams (F, M) | 3 × 64 | list B | list B' |
| wavefront_6streams (F, M) | 6 × 64 | list C | list C' |
| wavefront_short_tail (F, M) | 5 × 64 + 20 | list C | list C' |
| 2dsd_prefill_chunk (F, M) | 512 tokens | one graph 1897 (48 visits and drafter K/V) | 1833 |
| 2dsd_prefill_wavefront (F, M) | 192 tokens, chunk 64 | list D | list D' |
| 2dsd_prefill_wavefront_short_tail (F, M) | 3 × 64 + 20 | list E | list E' |
| 2dsd_advance_nodes (F, M) | 64 prefill; 4 nodes; advance twice | 165, 490, 175, 490, 175 | 157, 474, 167, 474, 167 |
| 2dsd_commit_nodes (F) | advance twice; commit slots 0, 1 | tree commit 24; prefix store 79 | – |
| 2dsd_draft_batch (F) | advance once; 2 leaves | draft 306 | – |
| 2dsd_prefix_store (F) | a hand-built append graph; then commit from slots | 79; 79 | – |

The 4 tree nodes are: slot 0 at P, depth 1; slots 1 and 2 at P+1, children of 0; slot 3 at P+2, child of 1 (FT:160-172). The readout mask is bits 1, 2, 3 (FT:174).

Wavefront lists. `P` = prelude graph, `C` = core graph, `O` = coda graph, `D` = DSpark commit (45).

- A: P171, C328 (chunk0 pass0), P171, C893 (2 streams), C1071, O171, D, C506, O175, D.
- A': 163, 312, 163, 877, 1055, 163, 45, 490, 167, 45.
- B: P171, C328, P171, C893, P171, C1359 (3 streams), O171, D, C1071, O171, D, C506, O175, D.
- B': 163, 312, 163, 877, 163, 1343, 163, 45, 1055, 163, 45, 490, 167, 45.
- C: P171, C328, P171, C893, then 4 × [P171, C1359, O171, D], C1071, O171, D, C506, O175, D.
- C': the same with 163, 312, 877, 1343, 163, 1055, 490, 167.
- D: P188, C391, P188, C1018, P188, C1546, O269, C1195, O269, C568, O274.
- D': 180, 375, 180, 1002, 180, 1530, 261, 1179, 261, 552, 266.
- E: P188, C391, P188, C1018, P188, C1546, O269, P188, C1546, O269, C1195, O269, C568, O274.
- E': 180, 375, 180, 1002, 180, 1530, 261, 180, 1530, 261, 1179, 261, 552, 266.

Not covered by fixtures: decoding without a drafter (taps off), and any two-device path.

## 8. Two devices

The second device has a full copy of the experts (section 2). Per layer (GR:355-457):

1. The router picks 8 experts on the main device. They are split into "hot" (main) and "cold" (second). Lists keep 8 lanes; lanes of the other side are -1.
2. Split rule, T ≤ 16 (dynamic): `n_hot = ceil(n_unique * pct / 100)`; the most frequently picked experts are hot, ties by lower id (CU:3412-3510). Fixed rule, T > 16 or switch off: a hot-expert table made at load (LD:823-824, GR:395-396).
3. To the second device: the FFN input `y` (cast to F16 and back if T > 32), the cold ids and weights (GR:411-413).
4. The second device computes its experts and sums them: `Σ w * down`, F16 if T > 16 (GR:416-419).
5. Back to the main device: that one [H, T] sum, added to the hot sum (GR:431-440).

The split is used only if allowed and the main device lacks some experts or T ≥ 512. A single-token decode also needs LUCE_INKLING2_SPLIT_T1 (GR:601-606, CH:23-28).

Split-KV (section 3.7) is a separate use of the second device for global layers. The core wavefront can also run the second device for all streams with LUCE_INKLING2_DUAL_PREFILL and at least 256 tokens per step (GR:1029-1033).

## 9. Environment switches

None of these is listed in server/docs/ENVIRONMENT.md.

| Switch | Default | Effect | Changes the graph | Source |
|---|---|---|---|---|
| LUCE_INKLING2_F32_CTRL | off | F32 controller weights and F32 router | yes | LD:270-271 |
| LUCE_INKLING2_SPLIT_PCT | 75 | share of experts that are hot | yes, with two devices | LD:272-279 |
| LUCE_INKLING2_SPLIT_EXP | E*pct/100 | split point; 0 or E disables the split | yes, with two devices | LD:281-289 |
| LUCE_INKLING2_DYNAMIC_SPLIT | on | per-step split for T ≤ 16 | yes, with two devices | GR:356-358 |
| LUCE_INKLING2_PREFETCH | off | adds weight prefetch nodes | yes, with two devices | GR:427-429 |
| LUCE_INKLING2_SPLIT_T1 | off | split also for one-token decode | yes | GR:601-606 |
| LUCE_INKLING2_DUAL_PREFILL | off | two-device core wavefront | yes | GR:1029-1033 |
| LUCE_INKLING2_DSPARK_TOPK | off | candidate-based Markov step; needs F16 fold_w, which the loader never makes, so it has no effect (from reading) | no in practice | GR:1671-1675, LD:1415 |
| LUCE_INKLING2_DSPARK | `mtp.safetensors` | drafter path, or `0`/`off` | yes (drafter graphs, taps) | BE:60-80 |
| LUCE_INKLING2_KV_TYPE | Q8_0 | `f16` for an F16 KV cache; a config value wins | yes (tensor types) | BE:129-136 |
| LUCE_INKLING2_VERIFY_WIDTH | config value; 0 = auto, up to 8 | tokens per verify; 1 turns DSpark off, 2–8 fixes the width | yes (T) | BE:662-666, server/src/inkling2/inkling2_backend.h:34 |
| LUCE_INKLING2_ADAPTIVE_VW | on | varies the width when it is not fixed | yes (T) | BE:674-677 |

GGML_CUDA_DISABLE_GRAPHS changes how graphs run, not what they compute.

## 10. Deliberate differences from old

None yet.

## 11. Not verified

- No claim here was checked on a GPU. Kernel formulas were read from one kernel per op; other kernel variants of the same op (WMMA, vec4, parallel, F16/Q8_0) were not compared.
- The exact rounding and quantization inside the fused controller, router and Q8_0 kernels. Fused and plain paths are not known to be bit-identical.
- No fixture or other run confirms the 2DSD executor policy, the verify-width rule or the sampling paths. All are read from the code.
- The GPU full sampler (server/src/common/geometric_sampler_cuda.cu) is not specified.
- The thinking budget (server/src/common/thinking_budget.h) and the grammar constraint are not specified. Both are shared code outside Inkling2.
- The snapshot format.
- The count of 60 tree planes is derived from CA:193-195, not observed.
- The bank contents in section 3.2 are derived from the code with the default block size.
