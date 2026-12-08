# Qwen4-35B-A3B-OBLITERATED EXL3 8bpw (`mul1`) + DFlash2 + Vision on Apple Silicon (Metal 4 NAX)

Native Apple Silicon Metal 4 NAX serving recipe for **[OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)** (derived from `Qwen/Qwen4-35B-A3B`) quantized to **EXL3 8.00 bpw (`mul1` codebook, 65,536-token Hessian calibrated)** ([BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-8bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-8bpw) @ `3eb0f8b3df4e`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `52df8ca5e2`) on macOS arm64 (96 GB+ unified memory recommended).

- **Verified `recipe-harness` gate on Apple M5 Ultra:** **10/10** logic (thinking on, **118.5 tok/s**, peak **164.3**), **9/10** logic (thinking off, **108.4 tok/s**, peak **163.0**, matching full BF16's 9/10), **6/6** vision (**80.5 tok/s**), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **5/5** tools, and **4/4 exact** speculative parity (**217.7** vs **107.3 tok/s**, **2.03x**, peak **257.8 tok/s**).
- **Up to 7.64x faster Metal 4 NAX prefill with zero decode regression:** 2048-row zero-VRAM-state prefill chunking + Metal 4 NAX BF16 GEMM + fused HC `down+inject` + 64-row grouped EXL3 MoE NAX (`p64`, `BK=32` + 4-SG rotations) + GDN-v3 chunkwise WY parallel Gated DeltaNet (`C=64`) + dense and GQA-8 sparse NAX FlashAttention QSA (`52df8ca5e2`) lift uncontended M5 Ultra 8bpw prefill to **5,303.7 tok/s** at 8K (**6.80x**), **5,610.7 tok/s** at 16K, and **5,955.3 tok/s steady-state** (**7.64x**) with **32/32 bit-identical greedy tokens** and only **+0.20 GiB** scratch VRAM.
- **Quantization shift less than half of abliteration itself:** On a 4-domain 2,048-token held-out eval against full OBLITERATED BF16, `8.00 bpw` achieves **`0.0224`** mean KL (vs `0.0465` at 4bpw and `0.0529` for the upstream abliteration shift itself), **`94.72%`** top-1 greedy agreement (**`98.63%`** on code), and **`99.85%`** top-5 agreement (**`100.00%`** on code, technical, and multilingual).
- **Verbatim lossless BF16 backbone + vision + official Qwen4 template:** All 30,720 routed expert matrices are EXL3 8.00 bpw (`30.16 GiB`); attention, Gated DeltaNet, shared experts, hyper-connections, embeddings, `lm_head`, and the 27-layer vision tower stay verbatim BF16/F32 (`6.09 GiB`), paired with 128-shard FP8 E4M3 PLE (`19.07 GiB`) and the official 11.9 KB Qwen4 `chat_template.jinja` for out-of-the-box tool calling, vision, and thinking toggles.
- **Full `262,144` BF16 KV context + `--vision` + OTF Q8 DFlash2 + `--instruct-sampling card`** out of the box (`--parallel 2` default), with one-line switches for `DRAFTER=blackfrost` (cyber DFlash2) or `DRAFTER=none`. Speculative rejection sampling guarantees bit-exact target outputs from `OBLITERATED-EXL3-8bpw` with zero effect on refusal behavior.
- **Automatic native libraries:** `python3 -m mac build` builds `tensorfold-native` (`ReleaseFast`) plus pinned `libtfgrammar.dylib` (`xgrammar v0.2.8` for JSON Schema / regex / tool calling), `libturbojpeg.0.dylib` (`libjpeg-turbo 3.1.4.1`), and `libwebpdecoder.3.dylib` (`libwebp v1.6.0`) directly into `../lib`.

**Live `recipe-harness` receipts:** [Run `20261207-151337-logic`](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-8bpw-m5/20261207-151337-logic/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen4-35b-obliterated-exl3-8bpw-m5.md) | [Ledger JSON](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen4-35b-obliterated-exl3-8bpw-m5.json)

---

## Quality vs OBLITERATED BF16 Weights

### 1. 4-Domain Held-Out Eval (`2,048` Tokens, Exact Full-Vocab Logits)

Evaluated directly against full BF16 `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` across 4 domains (`512` tokens each: Wikipedia prose, Python/Zig code, technical systems writing, and multilingual text):

| Checkpoint | Overall PPL | Delta PPL | Mean KL (`P_bf16 \|\| P_q`) | Median KL | p95 KL | Top-1 Match | Top-5 Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OBLITERATED BF16 Reference** | `5.5513` | `0.0000` | `0.000000` | `0.000000` | `0.000000` | `100.00%` | `100.00%` |
| **EXL3 8.00 bpw + FP8 PLE (`55.36 GiB`, this recipe)** | **`5.5100`** | **`-0.0413`** | **`0.022393`** | **`0.004910`** | **`0.099206`** | **`94.72%`** | **`99.85%`** |
| EXL3 4.00 bpw + FP8 PLE (reference) | `5.5918` | `+0.0405` | `0.046543` | `0.009746` | `0.207061` | `91.88%` | `99.56%` |
| *Base BF16 vs OBLITERATED BF16 (abliteration shift)* | *`5.5057`* | *`-0.0456`* | *`0.052857`* | *`0.013082`* | *`0.245279`* | *`91.10%`* | *`99.76%`* |

#### Per-Domain Breakdown (`8.00 bpw` vs OBLITERATED BF16, `511` Scored Tokens Each)

| Domain | BF16 PPL | 8bpw PPL | Mean KL | Median KL | p95 KL | Top-1 Match | Top-5 Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Code** | `2.4406` | `2.4382` | **`0.004924`** | **`0.000504`** | `0.020396` | **`98.63%`** | **`100.00%`** |
| **Technical** | `9.5661` | `9.5942` | `0.020570` | `0.013964` | `0.064380` | `93.15%` | `100.00%` |
| **Wikipedia** | `6.1493` | `6.0465` | `0.025467` | `0.006303` | `0.117230` | `94.91%` | `99.41%` |
| **Multilingual** | `6.6149` | `6.5166` | `0.038610` | `0.005499` | `0.180929` | `92.17%` | `100.00%` |

### 2. Layer-by-Layer Calibration Fidelity (`65,536`-Token Live BF16 Hessians)

All 40 transformer layers (`30,720` routed expert matrices) quantized with TensorFold's native Metal EXL3 quantizer (`8.00 bpw`, `mul1` codebook, Hadamard rotation + LDLQ + trellis Viterbi) using 128 x 512 live OBLITERATED BF16 MoE activation Hessians:

- **`gate_up_proj` SQNR (40 layers):** mean **41.89 dB** (range `41.13-42.87 dB`)
- **`down_proj` SQNR (40 layers):** mean **37.13 dB** (range `36.38-37.42 dB`)

---

## Verified `recipe-harness` Gate (`20261207-151337-logic`, Metal 4 NAX + `--vision` + NAX Q6/Q8 RadixArk DFlash2)

Served on 1x Apple M5 Ultra (macOS arm64, unified memory), `engine_commit = cf51e8072c`, `drafter = radixark` (`RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b218715`), `context = 65536`, `--vision`:

### 10-Question Logic Gate (`9/10` Off + `10/10` On)

- **Thinking Off** (`max_tokens=4096`): **9/10 (90.0%)** | **108.4 tok/s** (peak **163.0**) | 4,464 tokens | 41.2 s total | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10 (100.0%) - PASS** | **118.5 tok/s** (peak **164.3**) | 5,748 tokens | 6,067 reasoning chars | 48.5 s total | 0 cut | 0 `<think>` leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Trace |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness | `3` | **FAIL** (`1`, 96.7 tok/s, 2.61s) | **PASS** (`3`, 105.2 tok/s, 5.26s, 874c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/river-capacity/) |
| 2 | `syllogism` | Formal syllogistic logic | `C` | **PASS** (`C`, 137.3 tok/s, 3.89s) | **PASS** (`C`, 109.1 tok/s, 4.38s, 556c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential deduction | `Bob` | **PASS** (`Bob`, 115.4 tok/s, 3.63s) | **PASS** (`Bob`, 95.2 tok/s, 7.95s, 1,252c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction | `Delta` | **PASS** (`Delta`, 86.5 tok/s, 5.10s) | **PASS** (`Delta`, 134.1 tok/s, 3.67s, 543c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Base-rate Bayes | `25` | **PASS** (`25`, 139.6 tok/s, 2.75s) | **PASS** (`25`, 151.8 tok/s, 2.62s, 170c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential mutation | `23` | **PASS** (`23`, 129.4 tok/s, 2.70s) | **PASS** (`23`, 161.1 tok/s, 3.80s, 469c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/state-tracking/) |
| 7 | `code-trace` | Control-flow simulation | `68` | **PASS** (`68`, 100.6 tok/s, 3.69s) | **PASS** (`68`, 135.1 tok/s, 5.18s, 523c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Worst-case combinatorics | `21` | **PASS** (`21`, 76.9 tok/s, 7.25s) | **PASS** (`21`, 84.8 tok/s, 7.88s, 1,096c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (CRT) | `58` | **PASS** (`58`, 163.0 tok/s, 5.32s) | **PASS** (`58`, 164.3 tok/s, 4.24s, 427c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/modular-crt/) |
| 10 | `dedup-invariant` | Ratio invariant | `100` | **PASS** (`100`, 68.1 tok/s, 4.24s) | **PASS** (`100`, 111.5 tok/s, 3.53s, 157c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/dedup-invariant/) |

### Speculative Decoding (`RadixArk DFlash2 NAX Q6/Q8` vs Undrafted)

**217.7 tok/s** drafted vs **107.3 tok/s** undrafted (**2.03x** speedup) | **4/4 EXACT** greedy parity | **3.14 tok/round**, 44% accepted (`14.43 ms/round`):

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
| --- | ---: | ---: | ---: | ---: | --- |
| `prose` | 153.2 | 107.4 | **1.43x** | 0.47 s | **EXACT** (`563eaea23d77`) |
| `code` | 257.8 | 107.2 | **2.40x** | 0.42 s | **EXACT** (`3d83f83fec89`) |
| `structured` | 251.7 | 107.2 | **2.35x** | 0.47 s | **EXACT** (`4040d716f8a1`) |
| `list` | 208.2 | 107.5 | **1.94x** | 0.47 s | **EXACT** (`39490745818e`) |

### Built-in Vision (`6/6`, `80.5 tok/s`, `5.1 s` total) & Structured / Tools

- **Vision:** **6/6 (100.0%)**: `color-shape` (`red circle`, 93.8 tok/s), `ocr-code` (`CODE-4829`, 17.3 tok/s), `object-count` (`5`, 84.3 tok/s), `spatial-layout` (`triangle`, 97.4 tok/s), `multi-image-compare` (`164`, 83.9 tok/s), `chart-bar-max` (`B`, 81.0 tok/s).
- **Structured Output:** **18/18 obey**, **12/12** drafted == plain, bad regex -> HTTP 400.
- **Tool Calling:** **5/5** tool cases right.
### Comparison Across Qwen4-35B-A3B EXL3 Runs on Apple M5 Ultra (`recipe-harness`)

| Target (1x Apple M5 Ultra, Metal 4 NAX + `--vision` + DFlash2) | Logic Off | Logic On | Vision | Speculative (Drafted vs Plain) | Dashboard |
| --- | ---: | ---: | ---: | --- | --- |
| `Qwen4-35B-A3B EXL3 4bpw v2` | **10/10** (`125.2 t/s`) | **10/10** (`135.7 t/s`) | **6/6** (`76.0 t/s`) | 216.7 vs 116.2 (`1.86x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-m5/20261208-083844-logic/) |
| `Qwen4-35B-A3B EXL3 8bpw` | 9/10 (`94.1 t/s`) | **10/10** (`106.9 t/s`) | **6/6** (`64.5 t/s`) | 177.8 vs 108.2 (`1.64x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-8bpw-m5/20261207-151124-logic/) |
| **This recipe: `Qwen4-35B-OBLITERATED EXL3 8bpw`** | 9/10 (`108.4 t/s`) | **10/10** (`118.5 t/s`) | **6/6** (`80.5 t/s`) | **217.7** vs 107.3 (**2.03x**, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-8bpw-m5/20261207-151337-logic/) |
| Sibling CUDA recipe: [1x RTX 5090 32 GB](https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-5090) | **10/10** (`367.7 t/s`) | **10/10** (`395.5 t/s`) | **6/6** (`244.4 t/s`) | 292.8 vs 153.2 (`1.91x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-5090/20261207-072937-logic/) |
---

## Quickstart

### Prerequisites
- Apple Silicon Mac (macOS arm64) with 96 GB+ unified memory recommended (128 GB+ for comfortable multi-stream 256K context + prompt cache; set `MIN_RAM_GIB=0 CONTEXT=65536` to override)
- Xcode Command Line Tools (`clang`, `git`), `cmake`, Zig `0.17.0` (matches `.zig-version` in TensorFold), and Python 3.11+ with `huggingface_hub` (`pip install -U huggingface_hub`)

### Run
```bash
git clone https://github.com/BobClawblaw/qwen4-35b-obliterated-exl3-8bpw-metal.git
cd qwen4-35b-obliterated-exl3-8bpw-metal

# Validate resolved settings and serve command (no downloads or GPU access)
python3 -m mac validate

# Download pinned HF checkpoint + DFlash2 drafter, build TensorFold Metal + xgrammar + vision codecs, and start
python3 -m mac up

# Check health and host memory
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Explain how speculative decoding guarantees identical output distributions."

# Tail server logs or stop
python3 -m mac logs -n 50
python3 -m mac down
```

---

## Selecting a Speculative Drafter

The recipe defaults to **`DRAFTER=radixark`** (`RadixArk/Qwen4-35B-A3B-Dflash2`), and supports switching per invocation via environment variable or persistently in `local.toml`:

| `DRAFTER` value | Drafter used | Extra download | Notes |
| --- | --- | ---: | --- |
| `radixark` (default, alias `dflash2`) | `RadixArk/Qwen4-35B-A3B-Dflash2` | ~754 MiB | General-purpose block-8 DFlash2 drafter (OTF Q8 on Metal) |
| `blackfrost` (alias `cyber`) | `Blackfrost-AI/Cyber-Frost-35B-DFlash2` | ~754 MiB | Cyber / security specialized DFlash2 drafter |
| `none` (or `PROFILE=reference`) | Undrafted (`--no-drafts`) | 0 B | Plain target decode reference |

Note: upstream `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` omits embedded `mtp.*` tensors, so this recipe uses external DFlash2 drafters (`radixark` or `blackfrost`) or plain decode (`none`).

Examples:
```bash
# Cyber-specialized DFlash2 drafter
DRAFTER=blackfrost python3 -m mac up

# Full native 1M context (1,048,576 tokens) with vision on 128 GB+ Macs (~24.3 GiB KV/stream)
CONTEXT=1048576 PARALLEL=1 PROMPT_CACHE_GIB=32 python3 -m mac up

# Plain target decode without speculative drafting
DRAFTER=none python3 -m mac up

# Text-only, 1 stream, lower prompt cache for 96 GB Macs
VISION=false PARALLEL=1 PROMPT_CACHE_GIB=2 python3 -m mac up
```

---

## Configuration & Background Service

Copy `local.example.toml` to `local.toml` (gitignored) to override defaults for your Mac, or pass any setting as an upper-case environment variable (`PORT`, `HOST`, `CONTEXT`, `PARALLEL`, `DRAFTER`, `VISION`, `THINKING`, `INSTRUCT_SAMPLING`, `PROMPT_CACHE_GIB`, `MODEL_DIR`, `DRAFTER_DIR`, `BINARY`, `LIB_DIR`, `MIN_RAM_GIB`).

To generate a macOS `launchd` LaunchAgent plist under `tf_cache` (without auto-loading it):
```bash
python3 -m mac launchd --host 127.0.0.1 --port 30000
```

## License

Recipe scripts, tests, and documentation are licensed under the MIT License (`LICENSE`). TensorFold is licensed under Apache License 2.0 (`LICENSES/Apache-2.0.txt`). See `NOTICE` for full upstream model and drafter attributions.
