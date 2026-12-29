# Inkling2 2DSD: drafter, tree and executor

Part of [inkling2.md](inkling2.md). That file defines the source aliases (LD, TG, TD, EX, EH, BE, CA, CH, CU, GR, IN), the notation and the target layer.

2DSD decodes greedily. It runs the target's three core passes on several tokens of a speculative tree at once. A token passes through pass 1, 2 and 3 in three successive steps. Its greedy prediction after pass `d` is its **readout at depth `d`**. Depth 3 is the exact target.

## 1. Files and config

A drafter directory holds `config.json`, `model.safetensors` and `mask_embedding.pt` (LD:1753-1986). A path is 2DSD if its config has the object `loopedtf_drafter` (LD:1729-1750). `input_format` must be `loop-context` (LD:1787) and the Markov head `vanilla` (LD:1796).

| Config | Default (LD:1807-1819) |
|---|---|
| num_hidden_layers | 5 |
| num_attention_heads / num_key_value_heads / head_dim | 24 / 8 / 128 |
| intermediate_size | 9216 |
| block_size | 8 |
| rope_theta / rms_norm_eps | 1e6 / 1e-6 |
| dspark.markov_rank | 256 |
| feature_layers_per_loop | [2, 7, 12, 17, 22] |

Tensors (LD:1922-1972): `fc` [5H, H], `hidden_norm`, `norm`; per layer `input_layernorm`, `post_attention_layernorm`, `self_attn.{q_norm,k_norm,q_proj,k_proj,v_proj,o_proj}`, `mlp.{gate_proj,up_proj,down_proj}`; `markov_head.markov_w1` (F16), `markov_head.markov_w2` (Q8_0), `confidence_head.proj.{weight,bias}`. The loader stacks q, k, v into one matrix and gate, up into one matrix (from reading; see TD:265-268, TD:293-294).

`mask_embedding.pt` is an uncompressed PyTorch zip whose `data/0` is one BF16/F16/F32 vector (LD:1600-1727). The safetensors tensor `mask_embed` is a fallback (LD:1856-1861).

The output matrix of the drafter is a Q4_0 copy of the target's unpadded `output` rows if `output` is Q8_0, else `output` itself (LD:1900-1903, TD:307-309).

## 2. Node features and the tree layer

**Node features** of a node at depth `d`: the inputs of layers 2, 7, 12, 17 and 22, concatenated [5H], F16. Layer 2 comes from the prelude, 7, 12, 17 from core pass `d`, 22 from the coda (TG:529-635). They are stored at row `(d-1)*129 + slot` (TG:629-635, CH:151-193).

**Tree layer.** It is the target layer (inkling2.md section 3) with these differences (TG:316-447):

- A row attends to the committed prefix (up to `prefix_len`) and to the tree slots of its ancestors and itself (CU:4647-4812).
- Its convolution history comes from an earlier row of the same call, else a tree slot, else the committed prefix (CU:4494-4542).

Per-row metadata: `[slot, pos, plane, flags, 0, same-call history rows ×3, history slots ×3, ancestors..., self]`. Flags: LATER = 1, PADDING = 2 (CH:23-28, TG:658-747). Row counts are padded to {1,2,3,4,6,8,10,12,16,20,24,32,48,64, then multiples of 32}, path lengths to {8,16,32,64, then multiples of 32} (TG:41-51).

## 3. Drafter context and layer

### Context K/V

For each context token with features `f` (TD:38-79, TD:133-135):

```
c    = norm(fc @ f, hidden_norm)
for each drafter layer i:
    k, v = (K and V rows of wqkv_i) @ c
    k    = RoPE(norm(k per head, k_norm_i), pos)
    v    = v                       # no norm
    store k, v (F16)
```

`norm(x, w) = rms(x) * w` with the drafter epsilon.

### Block input

Per leaf, 8 columns (TD:248-253):

```
x = [ norm(embed(head_token), token_embd_norm) , mask_embed × 7 ]
```

The first column uses the target's `token_embd_norm` and epsilon.

### Layer (TD:262-296)

```
xn      = norm(x, input_layernorm)
q,k,v   = wqkv @ xn
q       = RoPE(norm(q per head, q_norm), pos)
k       = RoPE(norm(k per head, k_norm), pos)
v       = v
write k, v into the drafter cache at the block rows
attn    = attention(q, cached K, V; mask)      # scale 1/sqrt(D), F32, KV head = q head / 3
x       = x + o_proj @ attn
mn      = norm(x, post_attention_layernorm)
[g|u]   = gate_up @ mn                          # first half = gate
x       = x + down @ (silu(g) * u)
```

- Attention is `flash_attn_ext` over the whole cache span with an additive mask. It is not causal inside the block: every block column sees all 8 (TD:287-288, CU:5038-5065).
- `silu(first half) * second half` is what `ggml_swiglu` computes (new/deps/llama.cpp/ggml/src/ggml-cpu/ops.cpp:3175-3180, new/deps/llama.cpp/ggml/src/ggml-cpu/vec.cpp:437).
- RoPE is ggml NEOX with all `D` dimensions, base `rope_theta`, frequency scale 1 (TD:272-275). Element `i < D/2` pairs with `i + D/2`; the angle is `pos * theta^(-2i/D)` (new/deps/llama.cpp/ggml/src/ggml-cpu/ops.cpp:5906, 5981).

### Positions and cache rows

`P' = max(0, prefix_len - window_start)` rows of committed context. `L` = padded leaf count, `S` = padded span length (TD:202-206, TD:351-386).

| Entry | RoPE position | Cache row |
|---|---|---|
| committed prefix token | its position `p` | `p - window_start` |
| span entry `j` of leaf `l` | `prefix_len + j` | `P' + l*S + j` |
| block column `j` of leaf `l` | `head_position + j` | `P' + L*S + l*8 + j` |
| padding span entry | 0 | last row of the cache |

- `window_start = max(0, prompt_len - 2048)` is fixed for the whole request (BE:727-732). The context grows past 2048 during decoding.
- The cache has `max_ctx + 256` rows (CA:265). The call fails if `P' + L*S + L*8 + 1` exceeds it (TD:206-210). The attention span is that sum rounded up to 256 (TD:211).
- A leaf sees the prefix rows, its own `slen` span rows and its own 8 block rows (CU:5038-5065).
- Span features are read at `(depth-1)*129 + ancestor_slot`, where `depth` is the depth of the draft event (TD:374-377). The head itself is not part of the span.

### Heads

After the 5 layers: `h = norm(x, norm)`. Drop column 0. Columns 1..7 are slots `s = 0..6`; slot `s` predicts the token at `head_position + s + 1` (TD:298-304).

```
base_s = lm @ h_s                                   # no soft cap
cand_s = in each of 256 equal vocabulary ranges of size ceil(V/256), the 4 highest base_s
prev_0 = head_token
prev_{s+1} = argmax_{v in cand_s} ( base_s[v] + markov_w2[v] · markov_w1[prev_s] )   # ties: smaller id
conf_s = sigmoid( w · [h_s ; markov_w1[prev_s]] + b )
```

`cand_s` is 1024 ids, **not** the global top 1024 (CU:2702-2759). Token `s` is `prev_{s+1}`. The confidence uses the token before the slot, not the predicted one (TD:319-333). Sources: CU:4878-4999 (score), CU:5067-5089 (ties), CU:4999-5036 (confidence).

### Batching

- Up to 8 leaves per graph; more requests are split into groups of 8 in order (TD:180-191).
- Leaf buckets {1,2,3,4,8}; span buckets {0,4,8,16}; a span over 16 is an error (TD:18-31, TD:197-200).
- Graph cache key: (leaf bucket, span bucket, cache span) (TD:213-214).
- Extra leaves in a bucket copy request 0 with an empty span (TD:368-373).
- The call fails if the vocabulary is below 1024 (TD:172).

## 4. Target steps: advance, commit, prefix store

**Advance** (TG:1234-1307). Input: nodes (token, slot, position, depth, ancestor slots).

1. Prelude for nodes with depth 0, on plane 0.
2. Core for **all** nodes, one call: plane = node depth; LATER flag if depth > 0.
3. Coda and head for nodes whose depth + 1 is in the readout mask, on plane = depth. It returns greedy tokens.

The second-device split is allowed when a second device with a split exists (BE:810). Fixture `fused/2dsd_advance_nodes`: first call 165, 490, 175 nodes; second call 490, 175.

**Commit** (TG:1310-1369). Input: accepted slots in order; at most 16 per graph.

1. For all 24 physical layers, copy tree K/V of slot `i` to prefix position `prefix_len + i` in every plane, and shift the convolution state using the last 3 committed slots (CU:4815-4874).
2. Prefix store (below).
3. `prefix_len += n`.

Fixture `fused/2dsd_commit_nodes`: tree commit 24 nodes, prefix store 79.

**Prefix store** (TD:97-163): take the depth-3 features (`2*129 + slot`) of the committed slots and write drafter K/V at row `max(0, pos - window_start)`, with RoPE position `pos`.

## 5. Executor

### Parameters

| Name | Value | Source |
|---|---|---|
| R (depths) | 3 = core passes | BE:809 |
| k (block) | min(max(block_size, 1), 8) = 8 | EX:12-24 |
| d1, d2 (review depths) | 1, 2 | EX:12-24 |
| stage | 2b (review at d1, promotion and forks at d2); stage 1 if R < 3 | EX:12-24, EH:20-24 |
| draft confidence threshold | 0 (off) | EX:19 |
| frozen suffix | on | EH:33 |
| live node slots | 128 (slot 128 is scratch) | CH:25 |
| readout mask | bits d1, d2, R = depths 1, 2, 3 | EX:483-486 |

The config is not read from any switch or request field (BE:809).

### State

A trie of speculative nodes. Each node has: token, position, parent, slot, completed depth, role (Main, Frozen, Fork), `growing` flag, readouts for depths 1..3, children by token (at most one per token), and for a frozen head its frozen suffix list (EX:30-50). Free slots are a stack; the first allocation is slot 0 (EX:73-86). Allocation fails when no slot is free (EX:88-115).

The **cursor** is the node of the last emitted token. Its parent is the committed prefix.

A **block** is a drafted chain `[head, s1, ...]` waiting for its review. A **draft event** is `(head, depth)`.

### Start (EX:459-497)

1. `first` = greedy token from the prefill. Emit it. Stop if the emit callback says stop.
2. `limit = min(prompt_len + n_gen, max_ctx)`. Stop if `prompt_len >= limit`.
3. Make the cursor node: token `first`, position `prompt_len`, depth 0.
4. Queue the draft event `(cursor, R)` and run the draft events.

**Emit callback** (BE:770-780): apply the thinking budget (it may replace the token), append, stream. It says stop on cancel, on an EOS or end-of-turn token, or when `n_gen` tokens exist.

### One step (EX:498-556)

1. **Active set**: all nodes with depth < R, including non-growing ones, ordered by (position, node id). An empty set is an error.
2. **Advance** them all (section 4). Add 1 to each depth. Store the readouts.
3. **Verify** (below). If stopped, end.
4. **Review at d2** (stage 2).
5. **Review at d1** (stage 1).
6. **Run draft events.**

### Verify and commit (EX:290-374)

While the cursor's depth is R:

1. `t` = cursor readout at depth R (the target's greedy token). Emit it (the callback may change `t`).
2. If the cursor has a child with token `t`: that child is the next cursor. All other children and their subtrees will be dropped.
3. Else (**bonus token**): if not stopping, drop all children now, and create a child with `t`. If no slot is free, the request fails.
4. The old cursor joins the accepted list. The next cursor becomes the cursor.
5. If stopping, leave the loop. Else, for a bonus token, queue `(new cursor, R)`.

Then: drop the marked subtrees; commit the accepted slots (section 4); detach the new cursor from its parent; free the accepted slots.

Acceptance is token equality with the depth-3 readout. There is no sampling path.

### New anchor

`new_anchor(node, depth)`: take the node's readout `t` at `depth`. Do nothing if `t` is missing or a child `t` exists or no slot is free. Else add child `t` and queue `(child, depth)` if its position < `limit` (EX:165-178).

### Review of a chain: `scan(head, suffix, depth)` (EX:192-218)

1. Mark the head growing.
2. Walk the suffix. For each entry, compare its token with its parent's readout at `depth`.
3. Match: mark it growing; continue.
4. First mismatch: **freeze** the suffix from here (with frozen suffix off: drop that subtree). Then `new_anchor(parent, depth)` as Main. End.
5. All match: if the last node's position + 1 < `limit`, `new_anchor(last, depth)`.

**Freeze**: the first rejected node becomes Frozen and keeps the list of the rest. All of them stop growing (EX:180-190). Stopped nodes are still advanced, so they reach depth 2 and 3.

### Review at d2 (EX:243-288)

For each node `p` advanced in this step with depth = d2 and growing:

1. Find its Main child and its Frozen child. Without a Main child, skip.
2. `t` = readout of `p` at d2. If `t` is the Main child's token, skip.
3. **Promotion**: if `t` is the Frozen child's token and every node of the frozen list exists at depth d2: clear the list and `scan(frozen child, rest, d2)`.
4. **Fork** (else, stage 2b): if `p.position + 1 < limit`, `p` has no child `t`, and free slots > k (8): `new_anchor(p, d2)` with role Fork.

A promoted node keeps the role Frozen. The old Main child stays in the trie.

### Review at d1 (EX:220-241)

For each waiting block whose head has depth ≥ d1: remove the block; if the head is growing, `scan(head, rest, d1)`. All nodes of a draft are one step old then, so this is the first step after drafting.

### Draft events (EX:376-454)

For each queued event, in order:

1. Skip if the head is gone, not growing, already taken in this round, or has children.
2. `width = min(k, limit - head.position, free_slots + 1)`.
3. Record the block `[head]`. If `width <= 1`, stop here.
4. Span: if event depth < R, the slots of all ancestors from the cursor to the parent; if more than 16, stop here. At depth R the span is empty.

All collected heads are drafted in one call (section 3). Then, per head, keep `min(width-1, 7)` tokens (cut before the first confidence below the threshold, when it is above 0). Add them as a chain of Main children with depth 0, and append them to the block. Stop the chain if no slot is free.

A block that is only `[head]` still gets reviewed at d1: the scan then only calls `new_anchor(head, d1)`.

### Order that depends on a hash map

The blocks of the d1 review and the children in the d2 review are read in `std::unordered_map` order (EX:222-226, EX:254-258). This order decides slot numbers and event order, and, if a node ever had two children of one role, which one is used (from reading).

## 6. Request flow

**When 2DSD is used** (BE:717-721): a 2DSD drafter is loaded, the tree workspace is active, verify width is not 1, the request does not force single-token decoding, sampling is exact argmax (temperature ≤ 0, no penalty, no grammar), `n_gen > 2`, and nothing was restored from a snapshot.

**Prefill** (BE:722-764): set the drafter window; use the tree wavefront for a 3-pass model without a remote device when the prompt is longer than the chunk, else chunks. Cancel is checked before each call. The last chunk yields the first token.

**Fallback.** There is no fallback in the middle of a request: any failed call fails the request (BE:821-824). Other requests with a 2DSD drafter take the linear path: the 48 linear state slots are views of the tree prefix (CA:245-261), and since no DSpark drafter is loaded, they decode one token at a time.

**End**: EOS, end of turn, `n_gen` tokens, cancel, or an error. `max_ctx` cannot be passed because the request is rejected earlier if `prompt + n_gen > max_ctx` (BE:653-656).

**Next request** (BE:632-636, CA:359-392): the trie lives only inside one request. A reset sets `prefix_len` and the position to 0 and zeroes convolution states and tree pools. K/V memory is not cleared. Graphs stay built. Snapshots are refused for the tree workspace (BE:506-508).

So a 2DSD request always prefills from position 0 (from reading).
