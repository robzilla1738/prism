# Prism Living Weights — Reality Audit

- Generated UTC: `2026-12-21T03:57:15Z` (100% offline, 0 bytes downloaded)
- Git branch / HEAD: `living-weights` @ `7449e62` (`7449e62814cbc996643c446136405082ecd00993`); `main` = `7449e62`; tags: `9` frozen tags
- Tracked working tree clean: `False`
- Holdout Safetensors audited: **41** files, **13,414,946,933 B** (13.415 GB)
- Manifest SHA-256 matches: **41/41**; byte matches: **41/41**
- CSV SHA-256 matches: **41/41**; dominant dtype matches: **41/41**
- Stored dominant dtype counts (holdout 41): `{"BF16": 3, "F16": 5, "F32": 33}`
- Files with any gap/trailing/overlap bytes: gaps=0, trailing=0, overlaps=0
- Duplicate-content tensor extra bytes across holdout 41: **67,327,218 B** across 6 files

## Baseline `PTN\x01` / `PZS\x07` Roundtrip

- `target/release/prism` is stale pre-v7 (`PZS\x01`, no `--v7` flag): `compress -7` on `hf_smollm2_135m.safetensors` -> `189,116,319 B` (`-29.712%`), enc `16.39 MB/s`, dec `143.23 MB/s`, SHA-256 match `True`, peak RSS `1,822,277,632 B` (1.697 GiB).
- Current Phase 12 `v7:auto` (`PTN\x01`, via `target/w-inmem/inmem_bench`) on `hf_smollm2_135m.safetensors` (`269,060,552 B`): **`179,388,549 B` (`-33.328%`)**, `roundtrip_ok=True`, enc `1517.53 MB/s`, dec `2491.89 MB/s`, peak RSS `1,126,907,904 B` (1.050 GiB, `4.19x` input).

## Highlight: T5 / BART & High-Zero-Low16 / FP16-in-FP32 `F32` Files

| File | Dominant | Size (B) | Tensors | BF16-exact F32 tensors | low16==0 % | fp16-exact % | -0.0 | NaN | Inf | Subnorm | Dup extra (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hf_t5_base.safetensors` | F32 | 891,646,390 | 258 | 257/258 | 100.00% | 100.00% | 0 | 0 | 0 | 0 | 0 |
| `hf_t5_small.safetensors` | F32 | 242,043,056 | 132 | 131/132 | 100.00% | 100.00% | 0 | 0 | 0 | 0 | 0 |
| `hf_bge_small_en_v15.safetensors` | F32 | 133,466,304 | 200 | 1/199 | 18.52% | 100.00% | 4 | 0 | 0 | 0 | 0 |
| `hf_roberta_base.safetensors` | F32 | 498,818,054 | 203 | 1/202 | 12.72% | 100.00% | 31 | 0 | 0 | 0 | 0 |
| `hf_whisper_tiny.safetensors` | F32 | 151,061,672 | 167 | 0/167 | 12.61% | 100.00% | 18 | 0 | 0 | 0 | 0 |
| `hf_e5_small_v2.safetensors` | F32 | 133,466,304 | 200 | 1/199 | 12.56% | 100.00% | 20 | 0 | 0 | 0 | 0 |
| `hf_bart_base.safetensors` | F32 | 557,709,915 | 259 | 0/259 | 12.54% | 100.00% | 25 | 0 | 0 | 0 | 0 |
| `hf_wav2vec2_base_960h.safetensors` | F32 | 377,607,901 | 212 | 0/212 | 12.53% | 100.00% | 14 | 0 | 0 | 0 | 0 |
| `hf_gpt2.safetensors` | F32 | 548,105,171 | 160 | 12/160 | 9.18% | 9.19% | 0 | 0 | 0 | 0 | 46,137,344 |
| `hf_gte_base_en_v15.safetensors` | F32 | 547,119,128 | 135 | 0/135 | 6.19% | 48.10% | 1 | 0 | 0 | 0 | 0 |
| `hf_flan_t5_small.safetensors` | F32 | 307,867,048 | 190 | 0/190 | 0.10% | 0.11% | 0 | 0 | 0 | 0 | 0 |
| `hf_resnet50.safetensors` | F32 | 102,482,854 | 320 | 0/267 | 0.00% | 0.01% | 0 | 0 | 0 | 292 | 416 |

## Prior Doc Discrepancy Flags

- **`lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md:47`** claimed `3 `BF16`/mixed T5+BART models` — All three files (hf_t5_small, hf_t5_base, hf_bart_base) are 100% stored as F32 on disk (not BF16 dtype). Specifically: hf_t5_base (257/258 tensors, 99.9998% elements) and hf_t5_small (131/132 tensors, 99.9996% elements) are BF16-in-FP32 (the lone non-BF16 tensor in each is relative_attention_bias.weight); hf_bart_base has 0/259 BF16-exact tensors but 259/259 (100.00%) FP16-exact tensors (FP16-in-FP32, explaining low16==0 = 12.54% ~ 1/8).

## All 41 Holdout Safetensors Summary

| Split | File | License | Stored Dtypes | Size (B) | Manifest OK | CSV OK | low16==0 (F32) | uniq exp | top7 exp | top15 exp | -0.0 | NaN | Inf | Subnorm | Gap/Trail (B) | Dup (B) |
| --- | --- | --- | --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| holdout_v3 | `hf_albert_base_v2.safetensors` | Apache-2.0 | `{"F32": 47369088}` | 47,372,894 | OK | OK | 0.26% | 32 | 96.11% | 99.74% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v3 | `hf_all_minilm_l6_v2.safetensors` | Apache-2.0 | `{"F32": 90852864, "I64": 4096}` | 90,868,376 | OK | OK | 0.45% | 35 | 96.63% | 99.95% | 1 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v3 | `hf_bge_small_en_v15.safetensors` | MIT | `{"F32": 133440000, "I64": 4096}` | 133,466,304 | OK | OK | 18.52% | 29 | 95.39% | 99.93% | 4 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v3 | `hf_distilbert_base_uncased.safetensors` | Apache-2.0 | `{"F32": 267942120}` | 267,954,768 | OK | OK | 0.00% | 34 | 96.64% | 99.95% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v3 | `hf_mobilenetv3_small.safetensors` | Apache-2.0 | `{"F32": 10219872, "I64": 272}` | 10,241,912 | OK | OK | 0.00% | 67 | 95.24% | 99.38% | 0 | 0 | 0 | 0 | 0/0 | 264 |
| holdout_v3 | `hf_pythia_70m.safetensors` | Apache-2.0 | `{"F16": 140853356, "U8": 25165824}` | 166,029,852 | OK | OK | n/a | 23 | 95.97% | 99.97% | 108 | 0 | 6 | 202,089 | 0/0 | 20,977,754 |
| holdout_v3 | `hf_resnet18_a1.safetensors` | Apache-2.0 | `{"F32": 46796448, "I64": 160}` | 46,807,446 | OK | OK | 0.00% | 77 | 95.97% | 99.81% | 0 | 0 | 0 | 14 | 0/0 | 152 |
| holdout_v3 | `hf_smollm2_135m.safetensors` | Apache-2.0 | `{"BF16": 269030016}` | 269,060,552 | OK | OK | n/a | 33 | 96.62% | 99.97% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v3 | `hf_vit_tiny_p16.safetensors` | Apache-2.0 | `{"F32": 38960460}` | 38,974,140 | OK | OK | 0.00% | 31 | 96.52% | 99.81% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v3 | `hf_whisper_tiny.safetensors` | MIT | `{"F32": 151042560}` | 151,061,672 | OK | OK | 12.61% | 31 | 94.83% | 99.80% | 18 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v4 | `hf_bert_base_uncased.safetensors` | Apache-2.0 | `{"F32": 440425712}` | 440,449,768 | OK | OK | 0.00% | 35 | 97.37% | 99.95% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v4 | `hf_e5_small_v2.safetensors` | MIT | `{"F32": 133440000, "I64": 4096}` | 133,466,304 | OK | OK | 12.56% | 29 | 94.80% | 99.92% | 20 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v4 | `hf_flan_t5_small.safetensors` | Apache-2.0 | `{"F32": 307844608}` | 307,867,048 | OK | OK | 0.10% | 36 | 78.96% | 99.58% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v4 | `hf_gte_small.safetensors` | MIT | `{"F16": 66720000, "I64": 4096}` | 66,746,168 | OK | OK | n/a | 19 | 95.14% | 99.99% | 16 | 0 | 0 | 50,640 | 0/0 | 0 |
| holdout_v4 | `hf_qwen25_05b.safetensors` | Apache-2.0 | `{"BF16": 988065536}` | 988,097,824 | OK | OK | n/a | 38 | 97.13% | 99.95% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v4 | `hf_resnet50.safetensors` | Apache-2.0 | `{"F32": 102440608, "I64": 424}` | 102,482,854 | OK | OK | 0.00% | 88 | 95.78% | 99.58% | 0 | 0 | 0 | 292 | 0/0 | 416 |
| holdout_v4 | `hf_roberta_base.safetensors` | MIT | `{"F32": 498789732, "I64": 4112}` | 498,818,054 | OK | OK | 12.72% | 26 | 94.78% | 99.95% | 31 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v4 | `hf_snowflake_arctic_xs.safetensors` | Apache-2.0 | `{"F32": 90261504}` | 90,272,656 | OK | OK | 0.00% | 33 | 97.00% | 99.96% | 1 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v4 | `hf_swin_tiny.safetensors` | Apache-2.0 | `{"F32": 113153416, "I64": 230496}` | 113,412,768 | OK | OK | 0.00% | 32 | 96.60% | 99.91% | 0 | 0 | 0 | 0 | 0/0 | 211,288 |
| holdout_v4 | `hf_vit_base_p16.safetensors` | Apache-2.0 | `{"F32": 346270624}` | 346,293,852 | OK | OK | 0.00% | 32 | 96.96% | 99.96% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v5 | `hf_gpt2.safetensors` | MIT | `{"F32": 548090880}` | 548,105,171 | OK | OK | 9.18% | 36 | 89.82% | 99.91% | 0 | 0 | 0 | 0 | 0/0 | 46,137,344 |
| holdout_v5 | `hf_granite_embed_125m.safetensors` | Apache-2.0 | `{"BF16": 249291264}` | 249,313,784 | OK | OK | n/a | 36 | 96.54% | 99.96% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v5 | `hf_jina_embed_v2_base.safetensors` | Apache-2.0 | `{"F16": 274736640}` | 274,757,256 | OK | OK | n/a | 18 | 97.16% | 100.00% | 18 | 0 | 0 | 115,796 | 0/0 | 0 |
| holdout_v5 | `hf_modernbert_base.safetensors` | Apache-2.0 | `{"F32": 598620928}` | 598,635,032 | OK | OK | 0.00% | 36 | 96.64% | 99.97% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v5 | `hf_msmarco_minilm_l12.safetensors` | Apache-2.0 | `{"F32": 133441540, "I64": 4096}` | 133,469,020 | OK | OK | 0.00% | 33 | 94.88% | 99.93% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v5 | `hf_mxbai_embed_large.safetensors` | Apache-2.0 | `{"F16": 670283776}` | 670,328,392 | OK | OK | n/a | 18 | 97.49% | 100.00% | 110 | 0 | 0 | 487,197 | 0/0 | 0 |
| holdout_v5 | `hf_nomic_embed_v15.safetensors` | Apache-2.0 | `{"F32": 546926592}` | 546,938,168 | OK | OK | 0.00% | 33 | 96.55% | 99.96% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v5 | `hf_wav2vec2_base_960h.safetensors` | Apache-2.0 | `{"F32": 377582208}` | 377,607,901 | OK | OK | 12.53% | 30 | 96.37% | 99.96% | 14 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v6 | `hf_bart_base.safetensors` | Apache-2.0 | `{"F32": 557681664}` | 557,709,915 | OK | OK | 12.54% | 30 | 96.60% | 99.96% | 25 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v6 | `hf_colbert_v2.safetensors` | MIT | `{"F32": 438322176, "I64": 4096}` | 438,349,816 | OK | OK | 0.00% | 35 | 97.40% | 99.96% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v6 | `hf_nlptown_mbert.safetensors` | MIT | `{"F32": 669441044}` | 669,464,588 | OK | OK | 0.00% | 35 | 97.27% | 99.97% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v6 | `hf_t5_base.safetensors` | Apache-2.0 | `{"F32": 891615744}` | 891,646,390 | OK | OK | 100.00% | 40 | 83.21% | 99.16% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v6 | `hf_t5_small.safetensors` | Apache-2.0 | `{"F32": 242027520}` | 242,043,056 | OK | OK | 100.00% | 38 | 75.52% | 99.26% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v6 | `hf_yolos_tiny.safetensors` | Apache-2.0 | `{"F32": 25954944}` | 25,978,888 | OK | OK | 0.00% | 29 | 92.17% | 99.85% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v7 | `hf_ast_audioset.safetensors` | BSD-3-Clause | `{"F32": 346376252}` | 346,404,948 | OK | OK | 0.00% | 115 | 86.88% | 96.96% | 0 | 0 | 0 | 4,043 | 0/0 | 0 |
| holdout_v7 | `hf_bert_base_ner.safetensors` | MIT | `{"F32": 433268772}` | 433,292,294 | OK | OK | 0.00% | 35 | 97.49% | 99.96% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v7 | `hf_deberta_v3_mnli.safetensors` | MIT | `{"F16": 368848902, "I64": 4096}` | 368,877,646 | OK | OK | n/a | 21 | 96.13% | 100.00% | 23 | 0 | 0 | 132,929 | 0/0 | 0 |
| holdout_v7 | `hf_facial_emotions.safetensors` | Apache-2.0 | `{"F32": 343216156}` | 343,239,356 | OK | OK | 0.00% | 31 | 96.99% | 99.96% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v7 | `hf_falconsai_nsfw.safetensors` | Apache-2.0 | `{"F32": 343200776}` | 343,223,968 | OK | OK | 0.00% | 34 | 96.99% | 99.96% | 0 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v7 | `hf_gte_base_en_v15.safetensors` | Apache-2.0 | `{"F32": 547104768}` | 547,119,128 | OK | OK | 6.19% | 29 | 97.23% | 99.96% | 1 | 0 | 0 | 0 | 0/0 | 0 |
| holdout_v7 | `hf_roberta_go_emotions.safetensors` | MIT | `{"F32": 498668656, "I64": 4112}` | 498,697,004 | OK | OK | 0.00% | 34 | 94.94% | 99.95% | 0 | 0 | 0 | 0 | 0/0 | 0 |

## `~/.cache/huggingface/hub/` Safetensors

| File | Dominant | Size (B) | Stored Dtypes | low16==0 (F32) | uniq exp | top7 exp | top15 exp | Dup (B) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `/Users/rcourson/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet_HR/snapshots/a7a562f6fd16021180f2f4348f4de003a2d3d1e1/model.safetensors` | F16 | 444,473,596 | `{"F16": 440405156, "I64": 3981656}` | n/a | 29 | 95.43% | 99.94% | 3,815,762 |
| `/Users/rcourson/.cache/huggingface/hub/models--google--bert_uncased_L-4_H-256_A-4/snapshots/43ca9bbcdffc2f4220d09f6e4fc48c28bfffeede/model.safetensors` | F32 | 45,080,576 | `{"F32": 45071600}` | 0.00% | 30 | 96.74% | 99.93% | 0 |

Non-existent cache markers (`.no_exist`, skipped):
- `/Users/rcourson/.cache/huggingface/hub/models--google--bert_uncased_L-4_H-256_A-4/.no_exist/387825ce42dbb39b87911cdf8e383ee3b25184f8/model.safetensors`
