# Validation

Every run below uses the default thresholds.

## gravity-inversion

[anarkiwi/gravity-inversion](https://github.com/anarkiwi/gravity-inversion) is checked
with these settings:
- dependencies: `jennings`, `pysidtracker`, `deity-informant`, `vagrant-moses` and
  `wayward-eagle`;
- roots: `tools`, `tunes` and `tests`.

### Ground truth: before #83 (`b7a4038^`, with #83's pins)

Commit b7a4038 (#83) was a manual pass that replaced duplicates with library calls.
Before it, pysayme reports these:

| Project | Library |
|---|---|
| `tools/sidtrace.py:parse_labels` | `jennings.acme:read_symbol_list` |
| `tools/sidtrace.py:diff` | `pysidtracker.reglog:first_divergence` |
| `tools/disasm.py:_init_cover` | `jennings.coverage:call` |
| `tools/disasm.py:one_way` (inlined) | `jennings.coverage:one_way` |
| `tools/procedures.py:JMP` | `jennings.coverage.cfg:JMP` |

`RASTER` in `tools/disasm.py` equals a constant in `jennings.coverage._core`, a
private module that does not export it. It is reported only with `private = true`.
#83 removed it together with `_init_cover`, which is reported.

### Main (7cfcc2e)

pysayme reports these, all of which #83 missed:

| Project | Library |
|---|---|
| `tools/cflow.py:runs` | `deity_informant.masks:runs` |
| `JSR = 32` in `constructs`, `passes` and `residue` | `jennings.coverage.cfg:JSR` |
| `JMP = 76` in `gen_emomyst` | `jennings.coverage.cfg:JMP` |
| `COMPARE` | `wayward_eagle.census:COMPARE` |
| `MAX_CYCLES` | `jennings.coverage.components:MAX_CYCLES` |

Four further matches are judgement calls, kept with reasons in the allowlist:

| Project | Library |
|---|---|
| `flowgraph.reach` | `cgen.structure.subtree` |
| `eventlog.origins` | `acme.read_symbol_list` |
| `test_ghidra_ref._image` | `cgen.mlir.have_docker_image` |
| `irflow.ENTRY` | `cgen.traps.ENTRY` |

`pysayme rank` places these candidates first, each a different-shape duplicate:

| Project | Library |
|---|---|
| `cflow.full` | `wayward_eagle.c.model:sized` |
| `sidtrace.psid_parts` | `pysidtracker:load_psid` |
| `eventlog.song_mask` | `deity_informant.cgen.regions:code_bytes` |
| `Music._at` | `pysidtracker:SidImage.contains` |

## sigmfalyzer (4e23871)

pysayme checks the project against the installed `[project]` dependencies and
extras: 19 distributions, including numpy, scipy, scikit-image, numba, pandas,
matplotlib, scikit-learn and pymavlink. The index holds 40,746 library functions and
49,554 constants, compared against 330 project files.

Shape matching reports 8 function matches and 3 constant matches. All of the
function matches are false positives or private-API look-alikes:

- **Generic forwarding wrappers.** For example, the 2-statement `fm._refined` matches
  `scipy.linalg:solve_banded`. Each of these project functions matches between 2 and
  11 distinct library shapes, so the ambiguity rule drops them.
- **Matches in private modules.** `backend._slice` matches
  `scipy.signal._arraytools.axis_slice`, a real equivalent that is not public scipy
  API. `occupied` matches `sklearn.covariance._robust_covariance.c_step`, and
  `bracket` matches `scipy._lib._array_api.xp_ravel`. The public-path rule drops
  these.
- **`LORA_CODING_RATES = (1, 2, 3, 4)`.** This equals a scipy constant by value, but
  it is a `range`.

What remains is `DOWN = 3`, at two sites, matching `matplotlib.sankey:DOWN`. It is a
C4FM dibit level, so it belongs in the allowlist.

With public-API resolution (`*` imports, computed `__all__`, `.pyi` stubs and runtime
introspection), every runtime-exported function of `scipy.signal` (132),
`scipy.ndimage`, `scipy.special`, `scipy.interpolate` and `skimage.measure` is public
under its documented path. Examples are `scipy.signal:find_peaks`,
`scipy.signal:welch`, `scipy.signal:firwin`, `scipy.ndimage:uniform_filter1d`,
`scipy.ndimage:label` and `numpy.fft:fftfreq`. The 852 numba functions registered
with `@overload`, `@lower_builtin` and similar decorators are no longer public.

Making `scipy.linalg:solve_banded` public exposed `fm._refined` as a match. Its
2-statement body is shared by `solve_banded`, `cho_solve`, `cho_solve_banded` and
`lu_solve`, so the name-aware shape count makes it ambiguous. The findings are the
same as without public-API resolution: the two `DOWN` sites.

Runtime of `pysayme check` on 2 CPUs:

| | Cold cache | Warm cache |
|---|---|---|
| with introspection | 34 s | 6 s |
| `--no-introspect` | 17 s | 6 s |

On gravity-inversion, introspection takes a cold run from 2.5 s to 5.4 s. Warm runs
take 1.1 s either way, and the findings above are unchanged.

## Judged pairs

`tests/corpus` holds pairs of functions from projects that met the gate, each cut to
the two functions and the imports that name what they call (`tools/corpus_pair.py`),
with the verdict of whoever dealt with the finding: fixed as a duplicate, or allowed
with a reason that says it is not a copy. `tests/test_corpus.py` holds the gate to
reporting the first kind and to not reporting the second, and marks as expected
failures the pairs of the second kind that `reported = true` says it still reports.

The pairs judged not to be copies in the seven projects that met the gate at pysayme
0.15, and their scores from shingles alone (set Jaccard for a copy, the helper's
share for an inlined pair):

| Project | Pair | Relation | Score |
|---|---|---|---|
| pyjch | `spec_binding` -> `pysidtracker:find_code_all` | copy | 0.50 |
| pysidwizard | `binding` -> `labels` | copy | 0.45 |
| pysidwizard | `_memory_accessors.chunk` -> `pysidtracker:SidImage.slice` | copy | 0.55 |
| third-light | `em/capacitance.py:_assemble` -> `em/inductance.py:_assemble` | copy | 0.59 |
| third-light | `filament.py:_assemble_mixed` -> `filament.py:_assemble` | inlined | 0.71 |
| third-light | `_band_frame` -> `_moved` (a scalar form of `_moved` that was tried and not kept, rewritten from its description) | copy | 0.48 |

The 27 pairs fixed as duplicates in those projects score 0.53 to 1.00 as copies and 0.70 to 0.83 as
inlined, so the two kinds overlap: `EditorImage._byte` -> `read_editor_prg.byte`
(0.53), `PreviewSink.write` -> `ScopeSink.write` (0.54) and `split` -> `_split`
(0.56) were fixed, and `v0x_layout` is inlined in `v20_layout` at 0.70.

Five other measures were scored on the same pairs, in the seven projects as they
were before the gate was added. None separates the two kinds:

| Measure | Pairs judged not copies | Copies it loses |
|---|---|---|
| Jaccard weighted by each shingle's information among the project's other functions | `binding` 0.33, `_assemble` pair 0.53, `_assemble_mixed` 0.65 | every score falls by about as much: `v0x_layout` 0.64, `scopecli.py:build_parser` 0.68 and seven more; six pairs appear |
| a floor on the information a pair shares, in shingles of average information | `binding` shares 9.7 | copies share from 7.9 (`_real_defmon_sid_or_skip`) and 9.2 (`set_x`) |
| the number of other functions each side is near (Jaccard 0.45 or more) | one each, among 1,000 to 3,400 functions | as many as a copy has |
| multiset Jaccard, a repeated shingle counted each time | `spec_binding` 0.43, `binding` 0.45, `chunk` 0.56, `_assemble` pair 0.45, `_assemble_mixed` 0.67, `_band_frame` 0.31 | `set_jump` in `set_step` 0.67, one pair of tests |
| the name a call names kept as a token when the function does not bind it | `spec_binding` 0.14, `binding` 0.41, `chunk` 0.44, `_assemble` pair 0.52, `_assemble_mixed` 0.66, `_band_frame` 0.48 | `decode_replay` -> `depack_replay` (the shared-callee cut then drops it), one pair of tests; `_bound_conductor` -> `_conductor_bound` appears at 0.55 |

What the verdicts turn on is what differs, not how much is shared: the pairs fixed
differ in a constant, an attribute or an argument, and the pairs allowed in the
function called, the predicate or the formula. A token stream with every name erased
does not carry that. Keeping called names tells `spec_binding` from
`find_code_all` (0.50 to 0.14), and is the one measure that lost no copy when each
pair was scored alone, but in whole projects it changes which pairs the
shared-callee cut drops. The rule below reads the same fact for library pairs only,
and only where the index says which function a name stands for.

### Library pairs and what they call

The [known callees](matching.md#known-callees) rule holds a library match to what
the two functions call. It was checked on the corpus and on whole projects before it
was kept.

The corpus holds 33 pairs of a project function and a library function, from eight
projects as they were before the commit that dealt with each: 31 fixed as copies and
2 allowed as not copies. `tools/corpus_scores.py` prints the table. "Callees named"
counts the shingles in which each side names a known callee, the project's first;
"leaf" is a pair in which neither names one.

| Project | Pair | Verdict | Callees named | Score | With the rule |
|---|---|---|---|---|---|
| pyjch | `spec_binding` -> `pysidtracker.codescan:find_code_all` | not a copy | 4 / 5 | 0.50 | 0.43 |
| pysidwizard | `_memory_accessors.chunk` -> `pysidtracker.image:SidImage.slice` | not a copy | 0 / 4 | 0.55 | 0.55 |
| pysidwizard | `_image_accessors.byte` -> `pysidtracker.image:SidImage.byte` | copy | 0 / 4 | 0.79 | 0.79 |
| pysidwizard | `_image_accessors.chunk` -> `pysidtracker.image:SidImage.slice` | copy | 0 / 4 | 0.82 | 0.82 |
| pysidwizard | `_play_target` -> `pysidtracker.mos6502:follow_jmp` | copy | 0 / 4 | 0.50 | 0.50 |
| pysidwizard | `_Scan.word` -> `vagrant_moses.c64:read_vector` | copy | leaf | 0.46 | 0.46 |
| pymusicassembler | `_output_voices` -> `pysidtracker.mos6502:called_x_values` | copy | 0 / 7 | 0.54 | 0.54 |
| pymusicassembler | `_resolve_voice` -> `pysidtracker.mos6502:track_x` | copy | 0 / 3 | 0.77 | 0.77 |
| pymusicassembler | `_walk` -> `pysidtracker.mos6502:walk_calls` | copy | 0 / 4 | 0.77 | 0.77 |
| pymusicassembler | `_word` -> `pysidtracker.mos6502:peek_word` | copy | leaf | 1.00 | 1.00 |
| pysoundmonitor | `SoundMonitorPlayer.cadence` -> `pysidtracker.irqhost:TunePlayer.cadence` | copy | 4 / 4 | 0.60 | 0.60 |
| pygoattracker | `_byte_range` -> `pysidtracker.io:byte_range` | copy | 0 / 3 | 1.00 | 1.00 |
| pysidtracker | `run_to_rts_until` -> `vagrant_moses.cpu:run_to_rts` | copy | leaf | 0.63 | 0.63 |
| pysidtracker | `step_to_rts` -> `vagrant_moses.cpu:run_to_rts` | copy | leaf | 0.82 | 0.82 |
| pysidtracker | `trace_pcs` -> `vagrant_moses.cpu:run_to_rts` | copy | leaf | 0.72 | 0.72 |
| kimformer | `Session.start` -> `kimdos.board:Board.start` | copy | leaf | 0.71 | 0.71 |

The other 17 are functions nybulah held until its #88 (`880639e`) took them from
vagrant-moses 0.44.0, which they had moved to: `disk_map`, `capture_faults`,
`canonical_keep`, `block_kinds`, `parse`, `revolution`, `header_track`, `flux_capture`,
`from_g64`, `from_p64`, `from_d64`, `to_g64`, `to_p64`, `info`, `derive`,
`linear_headers` and `disk_ids`. Each scores 1.00 with and without the rule, and names
known callees on both sides (1 to 16 shingles in the project function): the same
functions, imported absolutely in the project and relatively in the library. The gate
did not report them at that tree: its index does not count them among what
vagrant-moses makes public.

All 31 copies keep their scores. Six are leaves. In seven only the library side names
a known callee: what the project function calls there is its own (`_word`,
`_LayoutError`) or a builtin, which agrees with anything. In eighteen both sides name
known callees, and they are the same ones. The corpus has no fixed copy in which the
two sides name known callees that differ.

Of the two pairs judged not copies, `spec_binding` shares ten shingles with
`find_code_all`, one of them only by calling `SpecBinding` where the other calls
`dejennings.find`, and falls from 0.50 (10 of 20) to 0.43 (9 of 21), under the 0.45
threshold.
`_memory_accessors.chunk` keeps 0.55: what tells it from `SidImage.slice` is an
offset and the project's own `_LayoutError`, neither of which the rule reads.

Whole projects: 65 runs over trees of 48 projects, each the parent of a commit that added or
widened the gate or removed duplicates (`tools/gate_history.py`), with the
dependencies as released at the commit's date, the allowlist left out, and the
behaviour and vectorize checks off. `tools/compare_reports.py` ran pysayme before and
after the rule on each. Before, 499 findings; after, 498. No within-project finding
changes, none is added, and one is removed: `spec_binding` ->
`pysidtracker:find_code_all` in pyjch (`5566ab0^`), the pair its owner allowed as
"not a copy: both only unpack a helper's result and pass it on". The trees with a
library function among their findings:

| Project | Tree | Findings | Library functions among them | With the rule |
|---|---|---|---|---|
| pymusicassembler | `7dbdc8f^` | 8 | 4 | 8 |
| pysidwizard | `b9ba3be^` | 11 | 5 | 11 |
| pysoundmonitor | `b6e10e7^` | 5 | 1 | 5 |
| pygoattracker | `2d85381^` | 10 | 1 | 10 |
| pysidtracker | `5272a11^` | 51 | 4 | 51 |
| deity-informant | `dd4cb4dc^` | 47 | 1 | 47 |
| syncsummoner | `a7accfc^` | 42 | 2 | 42 |
| kimformer | `3dcb5be^` | 2 | 1 | 2 |
| pymusicassembler | `3ac5b90^` | 7 | 4 | 7 |
| pysidwizard | `e8ecc0d^` | 11 | 5 | 11 |
| pygoattracker | `633f01e^` | 19 | 2 | 19 |
| pysoundmonitor | `82efb75^` | 5 | 1 | 5 |
| pyfuturecomposer | `69637ef^` | 1 | 1 | 1 |
| pysidtracker | `0914f37^` | 9 | 1 | 9 |
| pyjch | `5566ab0^` | 10 | 1 | 9 |

The library function findings the rule leaves include four that their owners allowed
as not copies. What differs in them is not a call to a known callee:
`render_wav` -> `networkx:write_graphml_lxml` (pysidtracker), `matched_scores` ->
`skimage.filters:threshold_niblack` and `dedupe` inlining `librosa:load`
(syncsummoner), and `_memory_accessors.chunk` above.

Three more trees could not be run: the gate settings of defmonv and
sp0256-al2-driver name a requirements file their commit added, and sentinel-solver's
pins no longer resolve.

The rule can only change a pair in which both sides name a known callee in a shingle
they share. Over the 65 runs the join yields 403 qualifying pairs before the
single-shape, privacy and scope rules; 55 are such pairs, and in 10 of them (6
distinct) the callees differ:

| Pair | Callees | Score | With the rule | Read as |
|---|---|---|---|---|
| pyjch `spec_binding` -> `pysidtracker:find_code_all` | `SpecBinding` / `dejennings.find` | 0.50 | 0.43 | not a copy, by its owner; the one finding removed |
| pyjch `_form.detect` -> `pysidtracker:probe_detector.detect` (private) | `detected` / `inferred` | 0.56 | 0.51 | builds a different finding; never reported |
| pygoattracker, pyfuturecomposer `render_wav` -> `pysidtracker:find_code_all` | `write_wav` / `dejennings.find` | 0.48 | 0.41 | renders audio, the other searches code; hidden before as one of two shapes |
| pygoattracker `render_wav` -> `awhbitahl.freerun:resume` (private) | `write_wav` / `_resumed` | 0.47 | 0.42 | unrelated; never reported |
| jennings-handler `boot` -> `awhbitahl.freerun:resume` (private) | `boot_flat` / `_resumed` | 0.50 | 0.42 | unrelated; never reported |
| nybulah `from_d64` -> `vagrant_moses.images.image:from_d71` (private) | `d64_to_g64` / `d71_to_g64` | 0.65 | 0.41 | the copy is of `from_d64` (1.00), not of its sibling |

The other 45 name the same callees and keep their scores: the nybulah copies above,
`initruns.py`'s `Run` in deity-informant against `awhbitahl.provenance` (1.00),
`cmd_xref` in awhbitahl against `jennings.cli` (0.68), `one_way` in gravity-inversion
against `jennings.coverage`, `SoundMonitorPlayer.cadence`, and `render_wav` against
`pysidtracker:render_player_wav` (1.00).

The callees add 14% to 21% to a distribution's cached index (pysidtracker, numpy,
scipy) and about a fifth to the time a cold index takes.

A pair the rule disqualifies still counts toward the
[single-shape rule](matching.md#known-callees). Counting shapes after the rule
instead would add findings: `render_wav` -> `pysidtracker:render_player_wav`
(1.00) in pyfuturecomposer (`91fb0a9^`) and pygoattracker (`166b8b6^`, `2d85381^`),
which is hidden because `render_wav` also matches `find_code_all` at 0.48, a match the
rule refutes. Nobody has judged those pairs, so the rule was kept to removals.

## Behavioural fingerprinting

Both projects were checked with `pysayme check --behaviour --jobs 2`, pinned to 2
CPUs.

### sigmfalyzer (4e23871)

The run used the discovered dependencies plus `fastcrc`, which sigmfalyzer only
reaches transitively, so it needs `extra-dists = ["fastcrc"]`. This gave about 5,500
library callables, compiled ones included, and 1,378 project functions. Findings:

| Project | Behaves like | Judgement |
|---|---|---|
| `elrs_stream.py:crc8` | `fastcrc.crc8:dvb_s2` | true; Rust, invisible to shape matching |
| `frsky.py:chip_crc` | `fastcrc.crc16:cms` | true |
| `frames.py:cc2500_crc`, `frames.py:afhds2a_crc` | `fastcrc.crc16:cms`, `:spi_fujitsu` | true; deliberate test oracles, allowlist |
| `tests/test_elrs.py:bitwise_crc8` | `fastcrc.crc8:dvb_s2` | true; deliberate oracle, allowlist |
| `backend.py:uniform_filter1d` | `scipy.ndimage:uniform_filter1d(mode='wrap')` | true; array-API backend wrapper, allowlist |
| `backend.py:_hann` | `scipy.signal.windows:hann(sym=False)` | true; backend, allowlist |
| `bits.py:popcount` | `numpy:bitwise_count` | true; numpy 2 only while the floor is 1.26, allowlist |
| `extract.py:_sinc` | `numpy:sinc` | true; written out to match the C++, allowlist |
| `signalling.py:_energy` | `sklearn.utils.extmath:squared_norm` | true; deliberately avoids BLAS |
| `analysis.py:_offsets` | `pandas.core.arrays.categorical:coerce_indexer_dtype` | equal on the probe domain (both cast the first argument to integers); unrelated |
| `tests/test_classify.py:_inside` | `pymavlink.mavexpression:demix1` | equal on finite inputs (`(a + b) / 2`); unrelated |

These are not caught, for the stated reasons:
- `wifi_dsss.py:crc16` takes a bit array, and no dependency computes a CRC of bits.
- `boxer/taps.py:final_taps` equals `firwin` only with a derived tap count and
  Kaiser beta.
- `synth.py:gaussian_pulse` equals `windows.gaussian(M, std) / sum` only under a
  reparametrisation (M, std from sps, bt).
- `reductions.py:taper` equals `tukey(width, 2 * share)` only for non-default
  `alpha`, and it is built from `np.hanning` in float32.
- `wifi.py:_circular_prefix_sum`, `estimators.py:_quantiles` and
  `fm.py:components` take 2-D arrays.
- `fm.py:at_least` is the tail of `scipy.stats.poisson_binom`, a distribution
  object rather than a callable with an array parameter.

Probes are 1-D, and parameters are bound one keyword at a time, so none of these can
join.

None of the research notes' deliberate near-misses are reported, apart from the
backend wrappers, `bits.popcount` and the `frames.py` oracles above, which behave
identically and are allowlist material. `reductions.running` and `reductions.moving`
are not reported.

The value-dependence and pass-through rules drop these, each a coincidence on the probe
domain:
- `hops.readings` as `numpy:divide`, on probes without a zero;
- `preamble._runs_of` as `scipy.signal:unique_roots`, which passes its input through;
- `preamble.side_gate` as `scipy.special:entr` up to scale, a normalisation bug with
  infinities;
- `tests/test_survey._die` as `pandas.core.common:maybe_make_list`, which wraps its
  input;
- `channels.runs` as `matplotlib.cbook:contiguous_regions`.

| sigmfalyzer, 2 CPUs | Cold cache | Warm cache |
|---|---|---|
| `check --behaviour` | 200 s | 84 s |
| `check` | | 11 s |

Warm runs spend their time running the project's functions, which are never cached.

### gravity-inversion

The run probes 641 library callables and 369 project functions, and reports
nothing. Cold: 19 s; warm: 5.3 s.
