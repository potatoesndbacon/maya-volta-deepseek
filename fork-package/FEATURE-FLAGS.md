# Feature flags and production state

Compared against official v1.1.60 `8b0a449c599fbb370a1dcc0979ae7c84d4310529`. The values in use were read from the live
engine on 14 December 2026, the settings file again on 20 December ([`production-settings.json`](production-settings.json)). Unset means not configured.
[`FLAG-OCCURRENCES.md`](FLAG-OCCURRENCES.md) gives the source lines as of 14 December; later settings are not in it. Some are upstream settings, not additions here.

## Added 18-20 December 2026

All off by default. Measured on four V100S at 150 W (TP4), 1214 UD-IQ2_XXS; [SETTINGS.md](../docs/SETTINGS.md) has the details.
A "round" is one pass that checks drafts and writes the next tokens; its "rows" are the tokens it checks.

| Setting | What it does | Default | In use |
|---|---|---|---|
| `MAYA_DS4_GPU_MISS` | An expert a token needs that is not in VRAM is pulled by the GPUs straight out of pinned RAM and computed there, not on the CPU. The value is the number of scratch slots a GPU; 36 covers six tokens with none of their six experts in VRAM. 5.3% less time a round in chat. | `0` (off) | `36` |
| `MAYA_DS4_GPU_MISS_NOWAIT` | With the above: a layer whose missing experts can all be pulled does not wait for the CPU's empty answer. 1.2% less time at one row. | `0` | `1` |
| `MAYA_DS4_GPU_MISS_BLOCKS` | How many GPU blocks share that pull. | `160` | unset |
| `DS4_DOWN_2D` | Reading prompts, with `DS4_DOWN_ZC`: part of each expert streamed from RAM (the down projection's columns) is fetched by the GPU's copy engine, so the fetch no longer competes with the prompt's math. The same bytes, checked at load. Prompts read 5-6% faster. | `0` | `1` |
| `DS4_CHUNK_MIN_LONG` | Reading prompts past 128K tokens of context: at least this many new tokens take the chunked path, where that is fewer than `DS4_CHUNK_MIN`. Replaced here by `DS4_CHUNK_MIN=96` at every length. | `0` (off) | unset |
| `MAYA_DS4_WIDE_ROUNDS` | Rounds that two conversations share (7-12 rows) take the faster exchange, routing, expert grouping and attention that only 6 rows or fewer took before. 6.3% less time a shared round. | `0` | `1` |
| `MAYA_DS4_Q8_WIDE` | The Q8_0 matrix kernels without per-column checks, for 7-12 rows too (with `MAYA_DS4_Q8_UNIFORM`). The same bits. 1.2% less time a round with two conversations. | `0` | `1` |
| `MAYA_DS4_SHARED_BALANCE` | Four GPUs cannot split the routed experts' nine blocks evenly, so one gets an extra block. This gives that GPU less of the shared expert, which evens out the wait. 1.4% less time a round with one conversation, 1.5% with two. | `0` | `1` |
| `MAYA_DS4_READ_BREAK` | While another conversation's prompt is read, the running answers write a round after every this many layers, instead of waiting for the whole piece. At 5 the longest pause went from 1.3-2.8 s to 0.3-0.65 s. | `0` (off) | `5` |
| `MAYA_DS4_LOOKUP_MIN` | Drafts copied from earlier text are checked only at match lengths that have been right at least this often: for copies, the floor that `--dspark-conf` sets for the drafter. 0 to 0.99. | unset (none) | `0.7` |
| `MAYA_DS4_DRAFT_REST` | `0`: draft again right after a round in which no draft was confident enough; `1`: rest one round first. No gain was shown for `0`. | `1` | unset |
| `MAYA_DS4_HC_ONE` | The hyper-connections' mixing and norm run inside the GPU exchange (all-reduce) before them, and the split beside it, instead of in launches of their own. Rounds of 1-6 rows; needs `MAYA_DS4_HC_FUSE=2` and `MAYA_DS4_TP4_POST=1`. The same bits. 3.5% less time a round with one conversation, 2.2% with two. | `0` | `1` |
| `MAYA_DS4_ROUTE_SIDE` | Choosing the experts and computing the shared expert run side by side in three launches, not one after the other, and the first GPU sends its picks to the CPU in one write. Rounds of 1-6 rows; needs `MAYA_DS4_HC_FUSE=2`, an odd `MAYA_DS4_DECODE_TRIM` and `MAYA_DS4_ROUTE_RANK=1`. The same bits. 2.4% less time a round with one conversation, 1.6% with two. | `0` | `1` |
| `MAYA_IQ_NE_CAP` | A window's expert kernels take at most this many of an expert's entries a pass (upstream #1971 uses 4 on Volta): two conversations' rounds of 9-16 rows no longer take the slow 16-entry kernel. The same bits. Alone, 9-12-row windows' expert time -32 to -43%, 7-8 rows -5 to -12%, 1-6 rows no change; such rounds are rare, so about 0.3-0.5% a round with two conversations (estimate). Per-request bit 10. | `0` | unset |
| `MAYA_DS4_UNB_FAST` | The Unbound adapter's correction of edited experts' outputs loads its values before summing, instead of waiting on each load in turn. The same bits. About 10 us -> 6 us a launch, roughly 0.7% a round with one conversation (estimate). Per-request bit 8. Engine test, 20 December, with `MAYA_IQ_NE_CAP=4`, `MAYA_DS4_EG_Y1=1` and `DS4_DRAFT_MULTI_PAR=1` (all four on against off, paired): a round -1.4% +- 0.6 with one conversation, -2.0% +- 0.9 with two (-6.3% at 7 or more rows). | `0` | unset |
| `MAYA_DS4_EG_Y1` | One conversation: its next token's Engram rows are read while its drafts are made, as two conversations' already are. Estimated under 1%. | - | unset |
| `DS4_DRAFT_MULTI_PAR` | Two or more conversations' drafts launched by a thread a card. The same drafts; -0.7% a round (19 December). | - | unset |
| `MAYA_LAB_TP3_ROWS`, `MAYA_LAB_TILE` | Three cards: decode sums of up to n rows (1-6) in a three-member one-exchange form with the step after it; `TILE=1` in tiles of one row. Contributed by stas-dok. | `0`, `0` | unset |
| `MAYA_LAB_EXTRA_MB` | Three cards: GPU 0 keeps VRAM copies of its slices of the hottest CPU-lane experts, up to this many MiB, read instead of pinned RAM. Contributed by stas-dok. | `0` | unset |
| `MAYA_LAB_X4` | Three cards: the expert cache favours experts missed again (`1`), and adds a predicted next miss (`2`). Contributed by stas-dok. | `0` | unset |
| `MAYA_LAB_COUNTERS`, `MAYA_LAB_IDS` | Logging: cache counters every 16 ticks; every written token's ID (keep `MAYA_LAB_IDS` unset on shared services: set to anything, even `0`, it logs). Contributed by stas-dok. | unset | unset |
| `DS4_SKIP_CTL` | Tests: a file whose first five bytes switch parts of prompt reading and writing from run to run (waiting for the routing, copy order, `DS4_DOWN_ZC`, `DS4_DOWN_2D`, `MAYA_DS4_EG_Y1`), to compare them inside one process. | unset | unset |

## Added 9-14 December 2026

All opt-in. "Bit" is the switch a request can turn off with `strata_tune {"bundle": <mask>}`, for comparisons inside one
process. Each kernel gives the same bits as the one it replaces. Gains are what was measured on four V100S.

| Setting | Meaning | Bit | In use |
|---|---|---|---|
| `DS4_INDEX_TC` | Indexer scores on Volta's FP16 tensor cores. | 14 | `1` |
| `MAYA_DS4_INDEX_FAST` | Faster key decoding for the above, 6 rows or fewer. | 23 | `1` |
| `DS4_DOWN_ZC` | Prompt reading: streamed down-projection columns gathered by the GPU out of pinned RAM, this many blocks. | - | `16` |
| `DS4_CHUNK_MIN` | Prompt reading (upstream setting): the fewest new tokens that take the chunked path; fewer go through windows of 16. Default 512. Follow-ups of 200-450 tokens read 34-46% faster at 96; see [SETTINGS.md](../docs/SETTINGS.md). | - | `96` |
| `MAYA_IQ_DN_PAIR`, `MAYA_DS4_DN_TP4` | Down-projection with four rows a warp (upstream 6fff5b9e), and its TP4 form for the 768-wide member. | 15, 16 | `1`, `1` |
| `MAYA_DS4_Q8_UNIFORM`, `MAYA_DS4_Q8_VECTOR` | Q8_0 products without per-column checks; whole 16-byte loads. | 17, 25 | `1`, `1` |
| `MAYA_DS4_Q8_SUBWARP` | Short Q8_0 rows, two a warp. 5-27% less kernel time; +0.2% in the engine, not shown to matter alone. | 19 | `1` |
| `MAYA_DS4_Q6_UNIFORM` | Q6_K output and draft projections without per-column checks. | 22 | `1` |
| `MAYA_DS4_AR5_ROWS` | Most rows a window's sum may have for the one-exchange form with five blocks. | 18 | `6` |
| `MAYA_DS4_TP4_POST` | That sum and the residual step after it in one kernel. | 24 | `1` |
| `MAYA_DS4_ATTN_REG`, `MAYA_DS4_ATTN_LINEAR` | Decode attention with the query in registers; a kernel for full windows. | 21, 29 | `1`, `1` |
| `MAYA_DS4_ROUTER_EXACT` | F32 router matrices that are widened BF16 read as BF16. `1` keeps one copy; `2` keeps both for comparisons and uses more VRAM. | 26 | `2` |
| `MAYA_DS4_GROUP_FAST` | Grouping a short window's experts by warp ballots. | 27 | `1` |
| `MAYA_DS4_ROUTE_RANK` | The router's picks by rank instead of repeated maxima. | 28 | `1` |
| `MAYA_DS4_TOPK_RADIX` | The indexer's 512 picks by radix passes within warps. | 30 | `1` |
| `MAYA_DS4_IQ2_PACKED` | IQ2 codebooks in 4 bits a value. 3-26% less kernel time; +1.6% on short prompts. | 31 | `1` |
| `DS4_UNDO_DRAFT` | The undo log covers the drafter's windows too. One conversation only: no effect with `--parallel 2`. | 20 | `1` |
| `DS4_LOOKUP_DEEP` | Prompt lookup searches further back for long matches. Shares bit 19. | 19 | unset |
| `DS4_TEST_LAYERS` | Tests: load the first n layers only. The text is nonsense. | - | unset |

`MAYA_DS4_RESIDENT_*`, `MAYA_DS4_AR_BLOCKS` and `MAYA_DS4_COMBINE_THREADS` are read by the engine under these names since
14 December; before, only their `STRATA_` names were, and the server set those.

## Other settings added by 14 December 2026

In the source before but not described here. "Bit" is the `bundle` bit, as above; `-`: none.

| Setting | What it does | Default | Bit | In use |
|---|---|---|---|---|
| `MAYA_DS4_AR_ONE` | The most values a GPU exchange may have to run in one step (every GPU reads all the others) instead of two; faster for a row or two. `0`: never. | `10240` (two rows) | 11 | unset |
| `DS4_ROUTE_WARP` | With `MAYA_DS4_ROUTE_FUSE`: one warp picks each block's top experts, the same picks. Like the next row, no effect where that fused routing does not run. | `0` | 2 | `1` |
| `DS4_PUB_FOLD` | With `MAYA_DS4_ROUTE_FUSE`: the fused routing's last block sends the picks to the CPU, with no launch of its own for it. No effect where that path does not run, as in the setup in use; `MAYA_DS4_ROUTE_SIDE` covers that case. | `0` | 3 | `1` |
| `DS4_X_EARLY` | With `MAYA_DS4_ROUTE_FUSE`: the layer's input goes to the CPU beside the router's math, not after it. | `0` | - | unset |
| `DS4_HC_MSN` | With `MAYA_DS4_HC_FUSE=2`: the hyper-connections' mix, split and norm in one launch, checked at load. Not together with `MAYA_DS4_HC_ONE`. | `0` | 1 | unset |
| `DS4_KV_ONE` | The attention's three steps on the window's key/value rows in one launch. No gain measured. | `0` | 4 | unset |
| `DS4_FIN_FOLD` | The query's (with `DS4_KV_ONE=1`) and the attention output's final rotation done inside the neighbouring launches. No gain measured. | `0` | 5 | unset |
| `MAYA_IQ_Q6_ROWS` | Q6_K matrix products with more rows a block, up to 8 columns. `0`: the older kernel. | on | 0 | unset (on) |
| `MAYA_IQ_NE_EXACT` | Expert kernels built for exactly 2, 3 and 6 tokens an expert, beside 1, 4, 8 and 16. `0`: only those four. | on | 12 | unset (on) |
| `MAYA_DS4_HOST_PAR` | One conversation's round: each GPU's launches for the drafter come from that GPU's own CPU thread, not all from one. `0`: one thread. | on | 7 | unset (on) |
| `MAYA_DS4_WORKER_SPIN_US` | How long those threads stay awake after a job before they sleep, in microseconds (0-5000). Longer reacts faster and uses more CPU. | `300` | 9 | unset |
| `MAYA_DS4_SEED_RUNS` | Two or more conversations: the drafter takes in all their new tokens in one pass on every GPU at once. `0`: one conversation after another. | on | - | unset (on) |
| `MAYA_DS4_DRAFT_TP_MULTI` | With `MAYA_DS4_DRAFT_TP=1`: drafts for several conversations in one pass over the four GPUs too. `0`: one conversation a pass. | on | - | unset (on) |
| `MAYA_DS4_LOOKUP_TRUST` | (From upstream v1.1.61) A long copied match that has been reliable is checked without running the drafter that round. `0`: always draft first. Per request: `strata_tune {"lookup_trust": 0 or 1}`. Changes which drafts are tried, not the model's own choices. | on | - | unset (on) |
| `DS4_EG_Y` | Two or more conversations: the next tokens' Engram rows are read from disk while the drafts are made, not after. `0`: after. | on | - | unset (on) |
| `DS4_EG_LATE` | Asks for a round's Engram rows after the GPU threads start, not before. No gain measured (+0.2%). | `0` | 13 | unset |
| `MAYA_DS4_SLOT_SYNC` | With `MAYA_DS4_SLOT_KEEP=1` and one conversation at a time (no effect with `--parallel 2`): saved conversations are also written to disk after each request, and the current one each time it has grown by this many tokens, so a crash or reset loses at most that much. | `0` (off) | - | `8192` |
| `MAYA_BG_TOOLS` | Server: names of tools, separated by commas. A request offering one of them is a background request: beside a chat its prompt is read after the chat's, and it writes only in some rounds. | unset (none) | - | unset |
| `MAYA_BG_EVERY` | Server: a background request writes in one of this many rounds (1-64). Per request: `strata_tune {"bg": n}`. | `2` | - | unset |
| `MAYA_DS4_NVTX` | Profiling: names the CPU phases of a round (check, pick, roll back, draft) in an Nsight trace. | `0` | - | unset |

## Added 16 December 2026: the Unbound runtime adapter

Off unless given; see the README's Unbound section and `tools/unbound/README.md`. "In use" is production on 16 December.

| Setting | Meaning | Default | In use |
|---|---|---|---|
| `--unbound FILE` (`MAYA_DS4_UNBOUND`) | Applies nokeep labs' DeepSeek-V4.1-Flash-1214 Unbound v2 overlay to the unedited GGUF weights as the model runs, for every conversation. `FILE` is the adapter `tools/unbound/make_adapter.py` writes. A baked adapter (`DENSE=`) also replaces the attention output and shared-expert weights; only the routed experts are then edited at run time. GGUF packs only. | unset | the baked adapter |
| `max_tokens_floor` (server config key; `max_tokens_floor_from`, default 4096) | A request asking for at least `max_tokens_floor_from` but fewer than this many output tokens gets this many; a raised cap that does not fit the context is shortened to the room left. | unset (off) | `32768` |

## Added 15 December 2026

The flat-row guard is the one setting on by default; the rest are test switches. The README's "Stray tokens in
code" section explains them. "In use" is the live engine on 15 December, which also runs `--dspark-conf 0.7`.

| Setting | Meaning | Default | In use |
|---|---|---|---|
| `MAYA_DS4_FLAT_GUARD` (`DS4_FLAT_GUARD`) | A verify row the round would use whose top token is below this is not used; that position is redone as a one-token step. `0`: off; at most 0.5. | `0.1` | `0.1` |
| `DS4_FLAT_TRACE` | Tests: a stderr line for every used verify row below this probability, with its window. | unset | unset |
| `DS4_ROUND_LOG` | Tests: a stderr line for each single-conversation verify round (position, window, tokens kept, drafts). | unset | unset |
| `DS4_STATE_DUMP`, `DS4_STATE_DUMP_END` | Tests: the conversation's rings, compressor state and compressed KV / index key rows into a file, at the first flat rows (up to 3) or after an `--ids` run. | unset | unset |
| `DS4_JUNK_DRAFTS` | Tests: every DSpark draft replaced by this token id. The text is wrong; it shows whether a window leaks into its earlier rows. | unset | unset |

## Earlier settings

| Flag(s) | Meaning and default in reconstructed source | Live state |
|---|---|---|
| `DS4_UNDO_LOG` | Rewind horizon in tokens; default 0 disables per-layer log. | `8192` (was `16384` in the 2026-11-13 snapshot) |
| `DS4_UNDO_HOST` | Put undo buffers in mapped pinned host memory rather than VRAM; default off. | `1` |
| `DS4_UNDO_VERIFY` | Read back and verify touched rewind slots; default off, diagnostic. | unset |
| `DS4_UNDO_FIRST` | Prototype in-place rewind before parking conversation slots; default off. | unset |
| `MAYA_DS4_DRAFT_TP` | (2026-11-25) `1`: DSpark blocks tensor parallel over the four GPUs; off: whole blocks (spread over GPUs 1–3 by default). Engine draft timer −27/−28 % a round vs spread; end to end within noise. | `1` |
| `MAYA_DS4_SPEC_RELAX` | (2026-11-25) **LOSSY** MARS-style relaxed verification at temperature > 0: a draft the exact rule rejects is kept when it is the target's top-1, or its top-2 with p2/p1 ≥ θ. Unset/0: the exact rule. Per request: `strata_tune {"spec_relax": θ}` (0 opts out). Paired in-process A/B +5.4 % [3.2, 7.8] (prose +4.3 %); quality suite at T=1 within spread. | `0.7` |
| `MAYA_DS4_UNDO_VEC` | (2026-11-25) undo commit in 16-byte units; default on, `0`: the byte loop. Exact. | unset (on) |
| `MAYA_DS4_THP` | (2026-11-22) `0`/unset: `MADV_NOHUGEPAGE` on anonymous RAM-tier mappings; `1`: huge pages as upstream. | `0` (config env and unit drop-in `thp.conf`) |
| `DS4_INDEX_ALL_FAST` | For eligible single-token, unrestricted indexer rows, select all when all positions fit top-k. Default off. | `1` |
| `DS4_INDEX_QUERY_SKIP` | Additionally skip query work in the applicable all-selected case; default off. | unset |
| `DS4_INDEX_CAND_ALL_FAST` | Extend fast selection to eligible candidate construction; default off. | unset |
| `DS4_INDEX_DIRECT_GATHER` | Direct row addressing for eligible selection; requires additional conditions including `DS4_INDEX_ALL_FAST` being present. Default off. | unset |
| `DS4_PACKED_ATTN` | Opt-in single-row packed FP4 attention path; source tests presence, so even `=0` is present. | unset |
| `DS4_PIPE_P2P` | Experimental direct pipeline peer copies; default off. | unset |
| `STRATA_DS4_AR_BLOCKS` | Reduce-scatter block count, bounded to existing flag layout; default original maximum 64. `MAYA_DS4_AR_BLOCKS` also present via aliasing. | `8` under both spellings |
| `STRATA_DS4_COMBINE_THREADS` | GGUF combine block size, rounded to warp multiples and capped at 256; invalid/small/unset falls back to 128. | unset: 128 |
| `STRATA_DS4_RESIDENT_BIAS`, `STRATA_DS4_RESIDENT_BIAS_TOP` | Penalize nonresident expert selection, with separately configurable first pick. Defaults 0; first-pick default follows bias. | bias `0`; top unset |
| `STRATA_DS4_RESIDENT_ABS`, `STRATA_DS4_RESIDENT_ABS_BLOCK` | Nonresident expert selection penalty: `ABS` at one row, plus `ABS_BLOCK` per extra verified row. **Since 18 December the default is `ABS` 1, `ABS_BLOCK` 0 (flat)**; before, both defaulted to 0. `ABS=0` turns it off (bit-exact checks such as `--multi-check` need that). Can change selected experts; mixture weights use unpenalized scores. A width-scaled penalty (`ABS_BLOCK` 2) cost about 5% perplexity; see the README's routing-penalty section. | `1`, `0` (also mirrored as `MAYA_DS4_...`; `2` until 18 December) |
| `STRATA_DS4_RESIDENT_TOPK`, `STRATA_DS4_RESIDENT_SKIP_W` | Optional resident top-k/weight skip controls, both default 0. | both `0`, also mirrored |
| `STRATA_DS4_CACHE_SCORE` | Weight expert-cache heat by router weight; default off. | unset |
| `STRATA_DS4_NO_LANE_WAIT` | Diagnostic experiment that skips a CPU lane wait; default off. | unset |
| `STRATA_DS4_PROF` | Bounded plain-step CUDA profiler range `<start>[,<len>]`; default off. Not total speculative decode. | unset |
| `DS4_TRACE_DECODE`, `DS4_TRACE_WARMUP`, `DS4_TRACE_STEPS` | Main-loop profiler range and NVTX tracing; enable by presence of TRACE_DECODE; defaults warmup 8, steps 64. NVTX compile conditional on header. | unset |
| `MAYA_LOOP_TOOL_REPS_ANY`, `MAYA_LOOP_TOOL_BLOCK_ANY` | Whole-conversation repeated tool-call note/block thresholds. Source defaults 6/9. | `4` / `6` |
| `AR_TRACE`, `MX_TRACE`, `MAYA_HAVE_NVTX` | Compile-time trace switches/header detection, not ordinary runtime flags. AR/MX trace macros are commented out; NVTX availability depends on build headers. | no AR/MX trace build enabled in carried source |

Upstream settings in use include `MAYA_DS4_HC_FUSE=2`, `MAYA_DS4_ROUTE_FUSE=2`, `MAYA_DS4_DECODE_TRIM=15`, `DS4_IQ_RP=4`,
`DS4_IQ_AHEAD=1`, `DS4_TP_GGUF_UNEVEN=1` and `DS4_DRAFT_COST=1`.

The engine in use (`63da8804...`, built 2026-12-20, source `eba18411`) runs TP4 with two serving slots of 524,288 tokens, a
UD-IQ2_XXS pack with the D1 drafter, prefill chunk 2048, DSpark at confidence 0.7, vision on, and four V100S at 150 W.
These are choices for one machine, not defaults.
