# This fork serves as a one-off checkpoint of kernel optimizations and other changes to improve V100 performance with Deepseek V4.1 Flash 1214 that I wanted to share, I do not intend to maintain this.
## It is EXTREMELY important to contribute or PR to upstream if you want to extend on optimizations or want to push some ideas up to upstream.

For the original information card of the main project, [click here](https://github.com/mw00/project-maya). Credits and thank you to [mw00](https://github.com/mw00) for making a good base for me and Deepseek to work on for this.

This checkpoint targets V100 performance while preserving quality. For that reason, it does not use attention-head
pruning or expert-tail skipping (`STRATA_DS4_RESIDENT_TOPK=0`,
`STRATA_DS4_RESIDENT_SKIP_W=0`). Adaptive resident-expert routing is enabled
and can change which experts are selected which may slightly change numerics, though the answers will always arrive to same conclusion.

## Checkpoint, 14 December 2026

This is the engine running on the four-V100S machine since 14 December: two conversations at once, 512K tokens each.
Every kernel added since the 7 December version is behind a setting and off by default;
[`fork-package/FEATURE-FLAGS.md`](fork-package/FEATURE-FLAGS.md) lists them.

Each row compares the engine with itself, its settings switched per request, on the same prompt, seed and drafts (gain:
the mean over pairs). All
the output was identical.

| Conversation | 12 December kernels | This checkpoint | Gain | Pairs |
| :--- | :---: | :---: | :---: | :---: |
| Short prompts | 82.4 tok/s | 92.7 tok/s | +12.3% | 48 |
| 34K tokens | 106.0 tok/s | 127.2 tok/s | +20.0% | 8 |
| 150K tokens | 90.2 tok/s | 109.7 tok/s | +21.6% | 8 |

It also fixes a stall at startup: a short first request within seconds of a start could hang a tensor-parallel group
for good. The cuBLAS warm-up that runs after a load and the first decode step could wait on each other.
The fixed engine did not stall in 12 starts; the one before it stalled in 2 of 3 under the same conditions.

## DeepSeek-V4.1-Flash-1214 (15 December 2026)

DeepSeek's 1214 RL checkpoint runs on this checkpoint's engine with no engine change (but see
[Stray tokens in code](#stray-tokens-in-code-the-flat-row-guard-15-december-2026) below: the engine has since gained a
guard against an engine fault that showed up with 1214). Unsloth's
[UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) uses the 1017 recipe: the same tensor
names, shapes and types, 156.88 GB of routed experts and a Q5_K Engram table, so it takes the same VRAM / RAM split.
Every weight changed, though, so the drafter and vision tower must be rebuilt from 1214 files:

```sh
# the drafter: DeepSeek's three drafter shards (model-00044..46-of-00048 of deepseek-ai/DeepSeek-V4.1-Flash-1214)
python tools/ds4/drafter_pack.py --dir <shards>
python tools/ds4/drafter_pack.py --dir <shards> --requant xs2 --experts IQ2_XXS --dense Q8_0 --lib <libggml-base.so> --out <model>/dspark
# the vision tower: unsloth's 1214 mmproj-BF16.gguf
python tools/ds4/vision_pack.py --dir <model>/vision --mmproj <model>/mmproj-BF16.gguf
python tools/ds4/pack_gguf.py --model <model>/UD-IQ2_XXS --drafter <model>/dspark/dspark-xs2.json --vision <model>/vision
maya-ds4 --pack <model>/UD-IQ2_XXS/maya-ds4 --pack-info
```

The serve front end needs no change either: 1214's `encoding/encoding.py` renders the same prompt text as 1017's (it
adds `tokenize_prompt`, which keeps special-token spellings in user text as plain text), and the tokenizer is identical.
Give the 1214 pack its own expert profile file: the engine writes routing counts back to it.

Measured on the four-V100S machine, two conversations at once, 512K tokens each, with the page cache warm (the first
requests after a start read the new 135 GB Engram file from disk: 76.0 tok/s for one conversation):

| | 1017 UD-IQ2_XXS | 1214 UD-IQ2_XXS |
| :--- | :---: | :---: |
| One conversation | 82.5 tok/s | 88.0 tok/s |
| Two at once (sum) | 115.4 tok/s | 119.0 tok/s |
| Drafts kept | 75.6% | 78.5% |

The two models write different text for the same prompts, so these are not paired comparisons (8 single and 6 pair
requests per model). AtomicChat's 1214 AD-IQ2_XS does not load: its Engram table is Q4_K, which the engine does not
read, and its experts need about 31 GB more RAM.

`drafter_pack.py --requant` now turns off transparent huge pages for itself and keeps its threads busy: beside a
running engine the requant was on course for over three hours, nearly all of it in the kernel compacting memory; it now takes
about six minutes with `--jobs 20`, with the same output bytes.

## Stray tokens in code: the flat-row guard (15 December 2026)

**What it looked like.** With 1214, code answers now and then contained a stray token: a Chinese character (`旬`,
`般若`) or a fragment such as `alc`, `ALSE`, `oplastic`. It usually appeared where a number was due after `5, `
inside lists like `iv(2, 5), iv(7, 9)`. The model typically noticed and corrected itself a token or two later.

**What it is.** It is a fault in the drafter and 1214's interaction with relaxed drafting. With DSpark, the full model checks a
window of drafted tokens in one multi-row pass. Now and then one row of that pass comes out flat: its top token has
only 2-4% probability, and it is always followed by the same tail of junk tokens. The same position computed as an
ordinary one-token step, or through the prompt path, gives a confident answer (`1` at 80-97% in the captured cases).
Any token sampled from such a flat row is close to random, hence the strays. What raises the rate:

- low-confidence drafts: `--dspark-conf 0.5` gave about 2 flat rows per 1,000 tokens, `0.7` about 0.5, and
  `0.8` none in 4,000 tokens, but each step up costs speed;
- a prompt read freshly in large chunks (`--prefill-chunk 1024`).

Plain decoding with DSpark off was clean in every test. A dump of the conversation's stored state (window ring,
compressor state, compressed KV and index keys) at a flat row matched an offline recompute within ordinary run-to-run
noise. So the fault is in how the multi-row pass computes that row, not in damaged state. The exact kernel-level cause is
still open. It was not checked on 1017; nothing found points at the weights.

**How the guard works.** After each check, the engine looks at the top probability of every row it is about to use:
the rows that accept drafts and the row that samples the next token. If one is below `MAYA_DS4_FLAT_GUARD` (0.1 by
default), the round keeps only the tokens before that row and rolls the rest back. The conversation's next round then
computes that position as an ordinary one-token step, with no DSpark draft and no prompt-lookup window. With two
conversations at once (`--parallel 2`), the redone position is a one-row entry in the shared pass. The redo does not
depend on which token was drawn, so sampling still follows the model's own distribution. Each catch costs one extra
round, about 20-40 ms on four V100S. Rows that are legitimately flat, such as open-ended text at temperature 1, also
take that extra round, but their output is unchanged.

Measured on four V100S, TP4, 1214 UD-IQ2_XXS, `--dspark-conf 0.7`: 16 requests, each with a freshly read 805-token
prompt and 500 tokens at temperature 1 (8,000 tokens per run). A stray here is a used row whose top token is below 10%.

| Run | Strays | Guard catches | Time |
| :--- | :---: | :---: | :---: |
| One conversation, guard off | 1-4 per 4,000 tokens | - | 3.29 s per 500 tokens |
| One conversation, guard on | 0 in 8,000 | 1 | 3.25 s per 500 tokens |
| Two at once, guard off | 4 in 8,000 | - | 7.11 s per request |
| Two at once, guard on | 0 in 8,000 | 2 | 7.14 s per request |

Settings:

- `MAYA_DS4_FLAT_GUARD` (or `DS4_FLAT_GUARD`): the threshold, 0.1 by default, at most 0.5. Set `0` to turn the guard off.
- `--dspark-conf 0.7` is recommended with it. It produces about four times fewer flat rows than the engine's default
  of 0.5 at the same speed, so the guard has less to catch.
- Test switches, all off by default: `DS4_FLAT_TRACE=<p>` logs every used row below p with its window;
  `DS4_ROUND_LOG=1` logs each check round; `DS4_STATE_DUMP=<prefix>` and `DS4_STATE_DUMP_END=<file>` write the
  conversation's state at a flat row or after an `--ids` run, for comparison; `DS4_JUNK_DRAFTS=<id>` replaces every
  draft with one token, which tests that a window cannot leak into earlier rows.

## Unbound: an abliterated adapter option (16 December 2026)

> DeepSeek-V4.1-Flash-1214 Unbound by nokeep labs (https://nokeep.ai), under the nokeep Unbound Attribution License
> 1.0. A derivative keeps "Unbound" in its name and carries this credit.

[nokeepai/DeepSeek-V4.1-Flash-1214-Unbound](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) is a
23 MB overlay on DeepSeek-V4.1-Flash-1214. In layers 7 to 38 it edits the matrices that write into the residual stream:
the attention output (`wo_b`), the shared expert's down projection and 64 routed experts' down projections a layer. Each
edit is a rank-3 projection with norm-preserving column scales, plus a rank-32 delta for some layers and a change to
the router's selection bias.

The engine applies it as an adapter on top of the unedited Unsloth GGUF. The model files are not rewritten.
Baking the edit into the quants fails for the 2-bit experts: an IQ2_S expert requantized with the edit ends up
1.4 to 2.7 times farther from the edited weights than the unedited expert is.

**Turning it on.** `--unbound FILE`, or `MAYA_DS4_UNBOUND=FILE` in a config's `env`. It applies to every conversation
from load. The start-up log prints what it edits and the credit line. GGUF packs only. Saved conversation caches were
computed without it, so give it its own folder (`MAYA_DS4_SLOT_DIR`).

**Two kinds of adapter file**, both built with `tools/unbound/` (see its README):

- **Baked (recommended).** About 1.4 GB. The attention output and shared-expert weights are Q8_0, Q6_K or Q5_K, and
  they hold the edit almost exactly. The file carries them already edited, in their own types and under the pack's own
  names. The engine reads them from the adapter instead of the model files, with plain reads and no mapping. Only the
  routed experts are edited as the model runs: each edited expert's input scale is applied inside the rounding that
  already runs before its down projection, and its output is projected before the experts are summed. That is one
  extra GPU step a layer.
- **All at run time.** 64 MB. Every edit is applied to each writer's output as the model runs:
  `W' x = P (W (D ∘ x)) + U (V x)`. Each term is linear, so each tensor-parallel member applies it to its own partial
  sum before the all-reduce, and the result is exact. That is about ten extra GPU steps a layer.

**Accuracy.** Each check below compares against the overlay's own applier, which edits the full-precision weights:

- On the CPU, with the engine's four-way split, the run-time edit matches it to a relative error of about 4e-8 on
  every writer checked (layers 12, 21, 30 and 37). The edit itself changes outputs by 1 to 5%.
- The baked Q8_0 weights (layers 7 to 26) keep 99.3 to 99.7% of the edit; the Q6_K and Q5_K ones (27 to 38) keep 93.7 to
  97%. Their rounding noise is 0.92 to 0.99 times that of Unsloth's unedited quant.

**Speed.** Four V100S, TP4, 1214 UD-IQ2_XXS, production settings, 8 coding prompts (805 tokens in, 400 out), greedy,
DSpark on. The arms produce different text and so keep different numbers of drafts, so the comparison is time per
verify round. Each arm ran in its own process; differences of 1-2% are within noise.

| Engine | ms per verify round |
| :--- | :---: |
| No adapter | 29.7 |
| Baked adapter | 29.7 |
| All at run time | 31.3 (+5%) |

The baked adapter also leaves one expert fewer in VRAM (5547 on the CPU lane against 5546). In a spot check of six
short prompts the baked and all-at-run-time adapters gave the same text where the edit showed. The edit's effect on
behaviour has not been measured with a deterministic A/B or a quality suite yet.

Not covered: the MTP (DSpark) layers, which the overlay does not edit, and `DS4_LANE_PARITY`'s per-member CPU rows,
which print a warning.

## Longer answers: `max_tokens_floor` (16 December 2026)

Some clients cap every answer at 8192 tokens, which cuts long file writes short. A config's `"max_tokens_floor": N`
makes the server raise any request asking for at least 4096 tokens (`"max_tokens_floor_from"`) but fewer than N to N,
and log it. Requests below 4096 are left alone. If a raised cap does not fit the context left, it is shortened to the room
left instead of the request being refused. Production uses 32768.

The snapshot below is older and was not repeated for this checkpoint.

## Routing penalty: flat by default (18 December 2026)

When an expert the router picks is not on the GPUs, the engine computes it on the CPU, which is slower. A penalty on those
experts' router scores (`STRATA_DS4_RESIDENT_ABS`) makes the router prefer ones already on the GPUs; the experts' mixture weights
still use the real scores. The recorded production settings scaled it with the verify window, `ABS` 1 plus `ABS_BLOCK` 2 per
extra row: 3 at two rows, 5 at three, 7 at four. That was tuned for speed alone. Measured on 17 December, it cost quality and
no speed, so the default is now a flat penalty of 1 at every window width (`ABS` 1, `ABS_BLOCK` 0). `STRATA_DS4_RESIDENT_ABS=0`
turns it off.

**Perplexity.** Four V100S, TP4, 1214 UD-IQ2_XXS, the engine's `--ppl` on 2,048-token sequences of code and docs. The penalty
acts only while generating, so these runs score one token at a time through the decode path (`DS4_PPL_STEP=1`, 4 sequences):

| Penalty | Perplexity | Change |
| :--- | :---: | :---: |
| Off | 2.0703 | |
| 1 (the new default, any window) | 2.0628 | -0.4% (noise) |
| 6 (about what a typical verify window got before) | 2.1729 | **+5.0%**, worse on all 4 sequences |

The engine's speed and routing flags are not the cause. With all of them on (the recorded settings) against all off, the prompt
path scores 2.2232 against 2.2207 on 8 sequences, -0.11%, with per-sequence differences both ways.

**Speed.** Production, the same 24 requests (6 prompts at temperature 0 and 1, twice each), the old setting against the new:
82.81 against 84.24 tokens/s (+1.8%, 15 of 24 requests faster), drafts kept 86.1% against 88.8%, GPU expert hit rate 99.87%
against 99.86%. Separate runs vary by about 5%, so read this as "no slower". More drafts are kept because the drafter never had
the penalty: a stronger one in the verify window made its guesses agree less often.

## Fix: window positions from the host (18 December 2026)

Found and fixed by [u/culyun](https://www.reddit.com/user/culyun/) ([fork and notes](https://github.com/culyun/maya-volta-deepseek/tree/vibe/fix-cli-arg-assumptions/vibe)).
Thank you.

On four V100-SXM2 32 GB cards (TP4, 1214 UD-IQ2_XXS) this fork answered with garbage: 4 of 12 sanity prompts right, where upstream
Maya 1.1.60 got 12 of 12. The decode window's position was read from a small GPU buffer instead of being passed to each kernel, in
preparation for CUDA graphs that this fork never captures. The position is passed from the host again, as upstream 1.1.60 does. With
that, u/culyun measured 12 of 12 sanity prompts and 9 of 9 needles at 1K to 6K tokens, and 3 of 3 needles at 114K.
Those numbers are for u/culyun's patch; the version here also removes the leftover buffer code. It has since run on four PCIe V100S
(TP4, 18 December): right answers, 3 of 3 needles at about 30K tokens, and 78.2 tok/s against 80.3 for the build before it, which is
within the variation between separate runs.

Why the GPU buffer gives wrong positions on those cards is not known; the PCIe V100S cards these builds run on did not show it. Reading
the code also showed that a layer-split or single-GPU run without `--threads` never filled that buffer. The buffer is gone, so that
case is closed too. If an older build of this fork gave you garbage, update and start with empty saved conversations
(`MAYA_DS4_SLOT_DIR`).

## Prompt chunk: 2048 in the recorded settings (18 December 2026)

`fork-package/production-settings.json` now has `--prefill-chunk 2048` instead of 1024. Measured on four V100S at 150 W, 1214 UD-IQ2_XXS,
with most experts in system RAM:

| | 1024 | 2048 |
|---|---:|---:|
| A 32,753-token prompt, alone | 28.3 s | 21.3 s |
| Decode (24 requests) | 84.2 tok/s | 80.3 tok/s |
| A ~26K prompt beside a generating chat (average of 5) | 58 s | 39 s |
| That chat's longest pause (median / worst of 5) | 2.6 / 4.2 s | 3.8 / 6.0 s |

The decode gap is about the size of the variation between separate runs. Use 1024 if steady output beside long prompts matters more.

## Three V100 PCIe cards: asymmetric TP3 and local expert slices (contributed, 19 December 2026)

Contributed by [stas-dok](https://github.com/stas-dok) (commit `2751ce92`) for DeepSeek V4.1 Flash 1214. Everything below is off unless its settings are given; the four-card setup above is unchanged. It was measured on the contributor's three cards, not on the four-V100S machine.

This build targets three 32 GiB cards with an x4 link on rank 0 and x16 links on ranks 1 and 2. It adds a small-row TP3 reduction path, independent tiles, optional rank-0 caching of local expert slices and experimental expert prediction. Prediction is disabled in the example. The local cache requires spare memory and an appropriate expert heat profile.

### Build

Use the upstream build prerequisites, CUDA 12.8 and an existing compatible llama.cpp source checkout. Set LLAMA_CPP_DIR to its root. The reference dependency revision was 3cf03257f219afbe7334045ff7c6a06ac68c627d.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_GGML_DIR="$LLAMA_CPP_DIR"
cmake --build build --target maya-ds4 -j6
```

### Settings

Use these settings with a compatible TP3 launcher. Order devices so the narrow link is first. These are overrides only. The reference deployment used Maya-S, Q6_K Engram, DSpark confidence 0.7 and one slot. The 13000 MiB pool is hardware-specific. Start with zero if memory headroom is unknown.

```sh
export DS4_TP_GGUF_UNEVEN=1 DS4_TP_UNEVEN_HEADS=1 DS4_TP_SHARES=1,4,4
export MAYA_LAB_TP3_ROWS=2 MAYA_LAB_TILE=1
export MAYA_LAB_X4=0 MAYA_LAB_EXTRA_MB=13000
export MAYA_DS4_SPEC_RELAX=0
unset MAYA_LAB_IDS MAYA_LAB_COUNTERS
```

Keep MAYA_LAB_IDS unset on shared services. Its presence enables token ID logging even when set to zero. Model files, heat profiles and deployment secrets are excluded. The live build reused existing objects. A clean build from this public snapshot has not yet been qualified.

The `MAYA_LAB_*` settings are described in [`docs/SETTINGS.md`](docs/SETTINGS.md) and [`fork-package/FEATURE-FLAGS.md`](fork-package/FEATURE-FLAGS.md).

## Context-length performance snapshot

Measured on 18 December 2026 on a Proxmox VM: an EPYC 7452 (24 vCPUs), 93 GiB of RAM, four Tesla V100S at 150 W passed through, TP4
with P2P, and the [recorded production settings](fork-package/production-settings.json) (two places of 524,288 tokens, prompt
chunk 2048, DSpark drafts, the [Unbound adapter](#unbound-an-adapter-option-16-december-2026)). The server was the one in daily use; no other request ran during a
measurement.

The prompts are one short Python function repeated to the exact length, each with its own first line, then a request for a rate
limiter. Output is 128 forced tokens, greedy, without thinking. Repeated code is easy for the drafter, so decode on your own work
will usually be slower. Up to 32K each figure is the median of three samples; above that there is one sample.

For the recorded two-card run, the CPU expert lane used about 88 GB of pinned
host memory. A load completed once in 420 seconds; repeat loads were sensitive
to memory pressure and model page cache. This is a measured workload constraint,
not a universal minimum-RAM specification.

## Recorded numbers on Unsloth DeepSeek-V4.1-Flash-1214-GGUF UD-IQ2_XXS, Weights 165.3gb, Engrams Q5_K / 135.2gb

Tokens per second. A is the request whose first token came first.

| Prompt tokens | Concurrency 1 prefill | C1 decode | Concurrency 2 prefill A / B | C2 aggregate prefill | C2 decode A / B | C2 aggregate decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2,048 | 1,060.4 | 154.5 | 1,000.2 / 547.6 | 1,059.6 | 80.0 / 77.2 | 157.3 |
| 8,192 | 1,561.0 | 131.6 | 929.6 / 771.5 | 1,522.4 | 72.6 / 69.8 | 143.1 |
| 16,384 | 1,675.1 | 142.3 | 921.8 / 832.4 | 1,655.7 | 70.8 / 70.2 | 142.6 |
| 32,768 | 1,739.4 | 141.9 | 897.4 / 852.5 | 1,696.8 | 75.5 / 69.6 | 141.3 |
| 65,536 | 1,728.5 | 138.4 | 868.2 / 845.3 | 1,686.8 | 73.6 / 61.8 | 135.4 |
| 131,072 | 1,632.8 | 119.7 | 803.6 / 793.2 | 1,583.0 | 69.3 / 69.6 | 138.9 |
| 262,144 | 1,445.1 | 129.6 | 709.6 / 705.2 | 1,408.1 | 69.4 / 55.7 | 125.1 |
| 523,760 | 1,155.3 | 122.2 | 568.9 / 564.3 | 1,126.4 | 77.7 / 48.1 | 125.9 |

Measured 18 December with `DS4_DOWN_2D=1`, 512 tokens written per request, medians of three runs up to 32,768 and one run above.
That switch reads prompts about 5 to 6% faster. The other [settings added that month](docs/SETTINGS.md#deepseek-faster-prompts-shared-rounds-and-shorter-pauses-opt-in-december-2026) came after this table was measured.
523,760 tokens leaves room for those 512 in a 524,288-token place.

Prefill, aggregate: the prompt tokens read, from the start of the first request to the last first token. Decode with two requests
counts only the time in which both write, so the aggregate is close to the sum of A and B, but medians of separate runs need not add up.

The table before this one had 34.5 / 72.9 and 69.0 in aggregate at 2,048: it wrote 128 tokens a request and counted
the seconds in which A waits while the end of B's prompt is read. That wait is real (about 2 seconds at 2,048, up to 9 at 523,760),
but in so short an answer it hid the writing speed.

The November table (13 November, the 1017 weights, an older build) used the same prompts with one sample a cell. One request alone
now reads prompts 38 to 46% faster at 2K to 512K; its figures for two requests writing were counted the old way and do not compare.
Those engines had places of 1,048,576 tokens and also read a 1,048,440-token prompt: 542.9 prefill and 68.3 decode alone. A pair of them decoded at 15.9 in aggregate; this README said 38.5 by mistake.

### Estimate: the same table at a regular V100's memory speed

**Calculated from the table above, not measured on V100 cards.** A V100S reads and writes its memory at 1,134 GB/s, a V100 at 900.
A test build took that difference away with paced copies inside GPU memory, on the same four V100S cards at 150 W each. Reading then took
13.1% longer at 8K tokens (used here for 2K and 8K) and 14.6% longer at 26K (used for 16K and up). Writing uses 19.2% longer, which
is a calculated limit: the copies slowed writing by more than slower memory alone should, so the real loss is probably smaller. Not tested:
prompts over 26K, two requests at once, and a V100's lower top core clock.

| Prompt tokens | Concurrency 1 prefill | C1 decode | Concurrency 2 prefill A / B | C2 aggregate prefill | C2 decode A / B | C2 aggregate decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2,048 | 938 | 130 | 884 / 484 | 937 | 67 / 65 | 132 |
| 8,192 | 1,380 | 110 | 822 / 682 | 1,346 | 61 / 59 | 120 |
| 16,384 | 1,462 | 119 | 804 / 726 | 1,445 | 59 / 59 | 120 |
| 32,768 | 1,518 | 119 | 783 / 744 | 1,481 | 63 / 58 | 119 |
| 65,536 | 1,508 | 116 | 758 / 738 | 1,472 | 62 / 52 | 114 |
| 131,072 | 1,425 | 100 | 701 / 692 | 1,381 | 58 / 58 | 117 |
| 262,144 | 1,261 | 109 | 619 / 615 | 1,229 | 58 / 47 | 105 |
| 523,760 | 1,008 | 103 | 496 / 492 | 983 | 65 / 40 | 106 |

## Added an Undo Log: faster prefill for tail edits and repeated edits in context

An undo log complements the slot prefix cache for tail edits and repeated prompt
variants. During generation, Maya updates its rolling attention caches; the undo
log saves each affected entry before it is overwritten. If you revise the end of
a prompt in the same live session, Maya can restore those saved entries and
continue from the edit instead of reading the unchanged prefix again. The
captured setting keeps up to 16,384 tokens of history in pinned host memory
(about 2 GB for one slot, 8 GB for four). If the log misses, Maya falls back to
normal prefill recomputation.

In the Maya web interface, on the monitor page it will tell you how many prefill tokens are replayed by the undo log.

Measured hit cases on the V100 production setup:

- A 2.3K-token tail edit with production slots enabled reduced time to first
  token from 12.46 s to 2.56 s (4.9× faster).
- A 9.8K-token tail edit with slots disabled took 7.4 s with a log hit versus
  19.5 s for a full reread (2.6× faster).
- Across 10 tails on a roughly 20K-token shared prefix, streaming requests took
  0.36–0.49 s per later tail versus 13.37 s for the first full read (27–37×);
  all nine later tails hit the log.
- In a production six-tail sweep over a roughly 7.4K-token prefix, later tails
  took 0.34–0.47 s versus 5.80 s for the first read (12–17×), with six hits
  and no misses.

It’s most useful for repeated iterative editing, prompt variants, evaluation suites, events where a loop guard hits, and other workloads that keep a long prefix and change only
the ending. It may miss after restoring a conversation from a disk slot, since the undo history is in memory.  

Before a write overwrites a ring or compressed-cache slot, the log records that
slot's old value. A covered rewind restores those values to return the logged
cache state to its earlier position. The log tracks which token positions are
covered and falls back to normal prefill when a rewind misses. This establishes
the restore behavior for covered writes; it does not guarantee bit-identical
full-model output against a cold recomputation.

Unset `DS4_UNDO_LOG` to disable.

**Fixed on 20 December 2026:** builds before this date kept undo records for only
the last 128 tokens of a longer read. After such a read, an edited, replaced or
repeated message started from partly outdated window rows: in our test the
probability of an obvious word fell from 99.9% to 57-95%, and it is 100% again
with the fix. If you use `DS4_UNDO_LOG`, rebuild from the current source, or unset
it until you do. `tests/ds4_undo_ring_test.cu` covers it.

## Expert-cache warm-up and GPU-count measurements

The expert swap cache learns which experts are being routed and moves frequently
used experts into VRAM. The ramp is very aggressive at the patched settings, though does not thrash the cache.

| GPUs and layout | Prose decode | Code decode | Prefill at 20K / 80K |
|---|---:|---:|---:|
| 4, TP4 | 66.1 tok/s | 98.1 tok/s | 1,282 / 1,294 tok/s |
| 3, PP3xTP1 | 44.5 tok/s | 67.7 tok/s | 720 / 719 tok/s |
| 2, TP2 | 39.0 tok/s | 46.7 tok/s | Not measured |

For this model, the three-GPU result uses pipeline parallelism; TP3 did not
load successfully at the time. The two- and three-GPU throughput figures are warmed runs;
they do not measure the cold-start ramp at those GPU counts.

### Three and two cards at 32K (21 December 2026)

TP3 loads with the engine's existing `DS4_TP_UNEVEN_HEADS=1` (since v1.1.54, experimental): the experts split over all
three cards (768 values each), the 64 attention heads over two of them. Set `--tp 3` (or `tp: 3` in the model's settings)
and that variable; without it the engine falls back to two-way tensor parallel and gives the third card its own layers.
Measured on the four-V100S machine (150 W each) with two or three of its cards, main `f75f07d4`, the recorded
settings except `--tp` and `--max-context 65536`, 1214 UD-IQ2_XXS with Unbound. The recorded-numbers method: a
32,768-token prompt, 512 tokens written greedily, three samples a case after a warm-up pass.

| Cards | Read, one chat | Write, one chat | Two chats: read each / together | Two chats: write each | Experts in VRAM | Host RAM in use |
|---|---:|---:|---:|---:|---:|---:|
| 4, TP4 (recorded numbers, 18 December) | 1,739 tok/s | 136-142 tok/s | | | | |
| 3, TP3 | 1,315 tok/s | 104.9 tok/s | 668 / 652, 1,264 tok/s | 66 / 61 tok/s | 48% (7,621 of 15,744) | 96 GB |
| 2, TP2 | 1,238 tok/s | 90.6 tok/s | 646 / 625, 1,212 tok/s | 47 / 48 tok/s | 31% (4,898 of 15,744) | 117 GB |

Time to the first word: about 25 s (TP3) and 26.5 s (TP2) for one 32K prompt, 50-54 s each for two at once. TP2
needs about 117 GB of host RAM for the experts the cards do not hold (`DS4_REQUIRE_ALL_RAM=1`). The TP3 runs used
none of the `MAYA_LAB_*` settings.

For patch-based installation guidance, see [AGENTS.md](AGENTS.md).
