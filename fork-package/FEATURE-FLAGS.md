# Feature flags and production state

Compared against official v1.1.60 `8b0a449c599fbb370a1dcc0979ae7c84d4310529`. The values in use were read from the live
engine on 14 December 2026, the settings file again on 20 December ([`production-settings.json`](production-settings.json)). Unset means not configured.
[`FLAG-OCCURRENCES.md`](FLAG-OCCURRENCES.md) gives the source lines. Some are upstream settings, not additions here.

## Added 9-14 December 2026

All opt-in. "Bit" is the switch a request can turn off with `strata_tune {"bundle": <mask>}`, for comparisons inside one
process. Each kernel gives the same bits as the one it replaces. Gains are what was measured on four V100S.

| Setting | Meaning | Bit | In use |
|---|---|---|---|
| `DS4_INDEX_TC` | Indexer scores on Volta's FP16 tensor cores. | 14 | `1` |
| `MAYA_DS4_INDEX_FAST` | Faster key decoding for the above, 6 rows or fewer. | 23 | `1` |
| `DS4_DOWN_ZC` | Prompt reading: streamed down-projection columns gathered by the GPU out of pinned RAM, this many blocks. | - | `16` |
| `DS4_CHUNK_MIN` | Prompt reading (upstream setting): the fewest new tokens that take the chunked path; fewer go through windows of 16. Default 512. Follow-ups of 200-450 tokens read 34-46% faster at 96; see [SETTINGS.md](../docs/SETTINGS.md). | - | `96` |
| `DS4_DOWN_2D` | Prompt reading: those columns by the copy engine. Prompts 5-6% faster. See [SETTINGS.md](../docs/SETTINGS.md). | - | `1` |
| `MAYA_DS4_WIDE_ROUNDS` | The one-conversation fast paths for rounds two conversations share. 6.3% less time a shared round. See [SETTINGS.md](../docs/SETTINGS.md). | - | `1` |
| `MAYA_DS4_Q8_WIDE` | Uniform Q8_0 kernels for 7-12 rows. See [SETTINGS.md](../docs/SETTINGS.md). | - | `1` |
| `MAYA_DS4_SHARED_BALANCE` | Shared expert split against the routed experts' odd block. 1.4-1.5% less time a round. See [SETTINGS.md](../docs/SETTINGS.md). | - | `1` |
| `MAYA_DS4_READ_BREAK` | Running answers write between the layers of another prompt's piece. Longest pause 1.3-2.8 s to 0.3-0.65 s. See [SETTINGS.md](../docs/SETTINGS.md). | - | `5` |
| `MAYA_DS4_LOOKUP_MIN` | The confidence floor for drafts copied from the context. See [SETTINGS.md](../docs/SETTINGS.md). | - | `0.7` |
| `MAYA_DS4_HC_ONE` | Hyper-connection mix, norm and split inside the all-reduce's launch. 3.5% (one conversation) and 2.2% (two) less time a round. See [SETTINGS.md](../docs/SETTINGS.md). | - | `1` |
| `MAYA_DS4_ROUTE_SIDE` | Routing and shared expert side by side in three launches. 2.4% (one) and 1.6% (two) less time a round. See [SETTINGS.md](../docs/SETTINGS.md). | - | `1` |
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

## Added 16 December 2026: the Unbound runtime adapter

Off unless given; see the README's Unbound section and `tools/unbound/README.md`. "In use" is production on 16 December.

| Setting | Meaning | Default | In use |
|---|---|---|---|
| `--unbound FILE` (`MAYA_DS4_UNBOUND`) | Applies nokeep labs' DeepSeek-V4.1-Flash-1214 Unbound v2 overlay to the unedited GGUF weights as the model runs, for every conversation. `FILE` is the adapter `tools/unbound/make_adapter.py` writes. A baked adapter (`DENSE=`) also replaces the attention output and shared-expert weights; only the routed experts are then edited at run time. GGUF packs only. | unset | the baked adapter |
| `max_tokens_floor` (server config key; `max_tokens_floor_from`, default 4096) | A request asking for at least `max_tokens_floor_from` but fewer than this many output tokens gets this many; a raised cap that does not fit the context is shortened to the room left. | unset (off) | `32768` |

## Added 15 December 2026

The flat-row guard is the one setting on by default; the rest are test switches. The README's "Stray tokens in
code" section explains them. "In use" is the live engine on 15 December, which also runs `--dspark-conf 0.7`.
These names are not in `FLAG-OCCURRENCES.md` or the package's patch yet.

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
| `STRATA_DS4_RESIDENT_BIAS`, `...BIAS_TOP` | Penalize nonresident expert selection, with separately configurable first pick. Defaults 0; first-pick default follows bias. | bias `0`; top unset |
| `STRATA_DS4_RESIDENT_ABS`, `...ABS_BLOCK` | Nonresident expert selection penalty: `ABS` at one row, plus `ABS_BLOCK` per extra verified row. **Since 18 December the default is `ABS` 1, `ABS_BLOCK` 0 (flat)**; before, both defaulted to 0. `ABS=0` turns it off (bit-exact checks such as `--multi-check` need that). Can change selected experts; mixture weights use unpenalized scores. A width-scaled penalty (`ABS_BLOCK` 2) cost about 5% perplexity; see the README's routing-penalty section. | `1`, `0` (also mirrored as `MAYA_DS4_...`; `2` until 18 December) |
| `STRATA_DS4_RESIDENT_TOPK`, `...SKIP_W` | Optional resident top-k/weight skip controls, both default 0. | both `0`, also mirrored |
| `STRATA_DS4_CACHE_SCORE` | Weight expert-cache heat by router weight; default off. | unset |
| `STRATA_DS4_NO_LANE_WAIT` | Diagnostic experiment that skips a CPU lane wait; default off. | unset |
| `STRATA_DS4_PROF` | Bounded plain-step CUDA profiler range `<start>[,<len>]`; default off. Not total speculative decode. | unset |
| `DS4_TRACE_DECODE`, `DS4_TRACE_WARMUP`, `DS4_TRACE_STEPS` | Main-loop profiler range and NVTX tracing; enable by presence of TRACE_DECODE; defaults warmup 8, steps 64. NVTX compile conditional on header. | unset |
| `MAYA_LOOP_TOOL_REPS_ANY`, `MAYA_LOOP_TOOL_BLOCK_ANY` | Whole-conversation repeated tool-call note/block thresholds. Source defaults 6/9. | `4` / `6` |
| `AR_TRACE`, `MX_TRACE`, `MAYA_HAVE_NVTX` | Compile-time trace switches/header detection, not ordinary runtime flags. AR/MX trace macros are commented out; NVTX availability depends on build headers. | no AR/MX trace build enabled in carried source |

Upstream settings in use include `MAYA_DS4_HC_FUSE=2`, `MAYA_DS4_ROUTE_FUSE=2`, `MAYA_DS4_DECODE_TRIM=15`, `DS4_IQ_RP=4`,
`DS4_IQ_AHEAD=1`, `DS4_TP_GGUF_UNEVEN=1` and `DS4_DRAFT_COST=1`.

The engine in use (`9d1c09d1...`, built 2026-12-18, source `007a9c1f`) runs TP4 with two serving slots of 524,288 tokens, a
UD-IQ2_XXS pack with the D1 drafter, prefill chunk 2048, DSpark at confidence 0.7, vision on, and four V100S at 150 W.
These are choices for one machine, not defaults.
