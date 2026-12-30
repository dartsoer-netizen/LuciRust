# Speed

**Rule.** The new engine is compared with the old one on the same machine, with the same model file and the same prompts. Prefill and decode are reported separately, with HIP graphs on and off, from builds with `GGML_HIP_GRAPHS=ON`. A byte-identical graph does not prove equal speed: fixtures cannot see a needless rebuild.

**The old engine.** Its figures are in the [root README](../../README.md#one-chip-or-another-card), measured at `e26cda48` with [`scripts/bench_inkling2_mini.py`](../../scripts/bench_inkling2_mini.py), without a drafter and on `hip:0` only. Measure it again next to the new one; do not compare against saved figures.

**The new engine** is measured with `new/scripts/real_model.py`, see [testing.md](testing.md#a-real-model).

## Measurements

Measured on 2026-12-29: RX 9070 XT, HIP graphs on, chunk 1024, context 16449, 3 repeats, 65 output tokens, debug build of `app/` against `build-hip`. Medians:

| prompt tokens | prompt s | first decode step ms | later token ms |
|---|---|---|---|
| 69 | 0.114 | 11.1 | 10.90 |
| 502 | 0.222 | 11.4 | 11.16 |
| 1024 | 0.346 | 11.8 | 11.52 |
| 2048 | 0.698 | 11.8 | 11.68 |
| 16384 | 6.009 | 12.6 | 12.44 |

Wall 43.7 s, load 6.2 s, peak video memory 13125 MiB. Single repeats still differ widely (69 tokens: 0.093 to 0.322 s).
