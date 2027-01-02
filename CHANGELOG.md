# Changelog

## 0.22.0 - 2027-01-02

Long context extension promotion gate. The routing gate
judges how tokens spread over experts and the scheduler gate
judges how requests are batched, but nothing decided whether
a widened context window may replace the incumbent window on
the same model. A scaling factor that does not match the
extension leaves positions past the trained range encoded by
a rule nobody evaluated. A needle test that only probes the
near half of the window promotes a far end that was never
measured, and retrieval degrades with position before it
fails outright. The KV cache grows linearly with the window,
so a window that fits one sequence can refuse the
concurrency the surface was sized for. A sliding window
below the advertised context drops early tokens out of
attention while the launch note claims the full span, and
silent truncation turns an overlong prompt into a shorter
prompt with material missing instead of an error. Short
prompt quality can also regress under the new position
scaling, which a long only eval never sees. None of these
raise an error at load time; the model serves, the window
reads larger in the config, and answers lose the far context
they were sold on.

- New `fde_toolkit.context_gate` module.
  `evaluate_context_promotion` takes candidate identity,
  incumbent identity, the serving surfaces that will run the
  configuration, measured records pinned to both versions
  with prompt length, answer position, and scores, latency,
  output length, and success per side where the incumbent
  window can hold the prompt, and a stated evaluation time,
  and returns promote, hold, or reject. Candidate and
  incumbent must agree on model name, version, and digest,
  tokenizer digest, environment, and architecture (layer
  count, KV head count, head dimension, original trained
  context, original RoPE theta), with different
  configuration digests and versions; a disagreement
  rejects.
- Extension shape is checked before any record is read. The
  candidate window must exceed both the incumbent window
  and the original trained context, inside an extension
  factor ceiling (8 by default). The scaling method must be
  known (linear, dynamic NTK, YaRN; none rejects) and the
  declared scaling factor must match the extension factor,
  candidate window over original context. The declared
  effective RoPE theta must recompute from the method:
  unchanged for linear and YaRN, scaled by the factor to the
  power head dimension over head dimension minus two for
  dynamic NTK. A YaRN candidate must declare the attention
  factor 0.1 times the natural log of the scaling factor
  plus one. The head dimension must be even. A sliding
  window below the advertised context rejects unless the
  caller explicitly allows it, and an overflow policy that
  silently truncates instead of rejecting rejects.
- Cache arithmetic must recompute. Declared KV bytes per
  token must equal two times layers times KV heads times
  head dimension times bytes per element, declared KV bytes
  at the candidate window must equal that times the window,
  and the declared extension factor must recompute. A
  headline number the arithmetic does not support rejects,
  whatever its value.
- Every declared serving surface must agree with the
  candidate on environment, model digest, and tokenizer
  digest, must support the candidate scaling method and the
  full candidate window, and must hold its planned
  concurrent sequences at the full window, padded up to its
  KV block size, plus resident non cache bytes inside a
  headroom fraction of device memory (0.95 by default). A
  candidate configuration already resident on a surface
  rejects. Required surfaces can be named, duplicate surface
  names hold, and omitting the surface list holds.
- Only records pinned to the candidate and incumbent
  versions in the candidate environment count, with
  configuration digests checked when present; a digest
  disagreement rejects, and records of another version or
  environment are reported and hold. Duplicate case ids
  hold. Records split at the incumbent window: short inside
  it, long past it. A prompt past the candidate window,
  prompt plus output past the window either side claims, an
  answer position outside the prompt, or baseline
  measurements on a long record the incumbent window cannot
  hold rejects, because those records cannot describe the
  run they claim.
- Long evidence must cover the window it sells. The longest
  measured prompt must reach a coverage floor of the
  candidate window (0.95 by default, a hold when unmeasured
  rather than a reject), every position bucket past the
  incumbent window must hold a stated minimum of long
  records, the long score overall and the worst bucket score
  must clear stated floors by interval, and the score drop
  from the first long bucket to the last must stay inside a
  degradation bound. Declared long score mean, worst bucket
  score, maximum prompt, and position coverage must
  recompute from the records.
- Short records judge regression under the new position
  scaling: quality overall and per slice, latency ratio,
  output token ratio, and error rate delta by interval
  against stated margins, with a long record p95 latency
  budget when stated, so a candidate that buys long context
  by damaging ordinary prompts does not promote.
- The measurement must sit inside a maximum age at the
  stated evaluation time, and the recorded rollback
  configuration must be the incumbent configuration. The
  gate fails closed to hold on missing, duplicated,
  malformed, or undersized evidence, and a measured reject
  still reports next to the holds. It cannot prove the
  scores came from the declared model, that the long records
  probe material as hard as production documents, or that
  the measured prompts cover production traffic; position
  buckets are prompt length bands, so answer material
  should sit across the prompt, and the cache arithmetic
  counts one key and one value vector per layer and KV head.
- CLI: `fde-toolkit context-gate CONFIG [--json]`, exit code
  0 promote, 2 hold, 3 reject, with a synthetic example
  config. The demo runs the gate on synthetic short and long
  records and labels them synthetic.
  `eval/run_context_gate_eval.py` measures the decision rule
  on seeded synthetic scenarios: 42 families at 20 scenarios
  each, clean near misses that promote, measured violations
  that reject, missing or unmeasured evidence that holds,
  and the undeclared slice family that promotes as a
  documented limit. No model was served and no long prompt
  was run for that eval.

## 0.21.0 - 2027-01-02

Mixture of experts routing promotion gate. The scheduler gate
judges how requests are batched and the calibration gate judges
the number attached to an answer, but nothing decided whether
a routing configuration may replace the incumbent routing on
the same sparse model. One hot expert can saturate its
capacity and drop tokens past the cap, so answers lose the
expert computation they were routed to while latency improves
because dropped tokens do less work. A few experts can take
nearly every token while the rest sit resident in memory and
unused. The declared expert capacity may not match the
capacity factor arithmetic, so the drop rate in production is
not the one the launch note priced. Router weights left
unnormalized above top k one let the expert contribution
scale drift, and an expert parallel degree that does not
divide the expert count makes the placement the memory
estimate assumed unbuildable. None of these raise an error at
load time; the model serves and quality leaks in a way
averages hide.

- New `fde_toolkit.routing_gate` module.
  `evaluate_routing_promotion` takes candidate identity,
  incumbent identity, the serving surfaces that will run the
  configuration, paired batch records of the same measured
  batches under both configurations with candidate expert
  assignment counts, dropped assignments, and quality,
  latency, output length, and success per side, and a stated
  evaluation time, and returns promote, hold, or reject.
  Candidate and incumbent must agree on model name, version,
  and digest, tokenizer digest, environment, and architecture
  (expert count, shared expert count, parameters per expert,
  hidden size), with different configuration digests and
  different versions; a disagreement rejects.
- Routing shape is checked before any record is read. Top k
  must sit below the expert count, so a candidate selecting
  every expert rejects as a dense model paying sparse
  bookkeeping, and the active expert fraction must clear a
  ceiling (0.25 by default). The scoring function must be
  known (softmax, sigmoid) and router weights must be
  normalized when top k is above one. Group limited routing
  must name a group count dividing the expert count and a
  groups per token count inside it. A load balancing method
  must be declared: an auxiliary loss coefficient inside
  bounds (0.0001 to 0.1 by default) or an aux free bias
  update rate inside bounds (at most 0.01 by default); no
  balancing rejects.
- Capacity and parameter arithmetic must recompute. The
  capacity factor must sit inside a band floored at one, so
  capacity never plans to drop tokens at perfectly balanced
  load, and capped at 2.5 by default, with the implied
  padding fraction under its ceiling. The declared expert
  capacity at the declared reference batch size must equal
  the ceiling of capacity factor times top k times reference
  tokens over expert count. Declared total expert parameters,
  active parameters per token, active expert fraction, and
  dispatch plus combine payload bytes per token (two ways
  times top k times hidden size times bytes per parameter,
  an upper bound assuming every assignment crosses a device
  boundary) must likewise match the declared architecture,
  and the payload must clear its ceiling.
- Every declared serving surface must agree with the
  candidate on environment, model digest, and tokenizer
  digest, must support the candidate scoring function and
  top k, and must place experts at an expert parallel degree
  dividing the expert count. Per device expert bytes,
  counting shared experts as replicated on every device,
  plus resident non expert bytes must fit device memory
  inside a headroom fraction (0.95 by default). A candidate
  configuration already resident on a surface rejects.
  Required surfaces can be named, duplicate surface names
  hold, and omitting the surface list holds.
- Only paired batch records pinned to the candidate and
  incumbent versions in the candidate environment count, with
  configuration digests checked when present; a digest
  disagreement rejects, and records of another version or
  environment are reported and hold. Duplicate case ids
  hold. Each record must account for every assignment:
  accepted expert counts plus dropped assignments must equal
  tokens times top k, no expert may accept past the capacity
  the declared factor implies for that batch size, and
  dropped assignments with no expert at capacity reject as
  unexplained under a uniform per expert cap.
- Routing quality is judged from the records and the
  declared numbers must recompute from them within a
  tolerance: dropped assignment fraction (0.01 ceiling by
  default), load imbalance ratio in aggregate (1.5) and in
  the worst batch (1.75), normalized assignment entropy
  (0.95 floor), and dead expert fraction (0.05 ceiling).
- Paired outcomes are judged by interval: quality overall
  and per slice against non-inferiority margins, latency
  ratio and optional p95 latency, output token ratio inside
  a band, and error rate delta, so latency bought by
  dropping tokens or a collapsing slice does not promote.
  The measurement must sit inside a maximum age and the
  recorded rollback configuration must be the incumbent.
- The gate fails closed to hold on missing, duplicated,
  malformed, or undersized evidence, and a measured reject
  still reports next to holds. It cannot prove the
  assignment counts came from the declared router, that
  every layer routes like the aggregate counts, or that the
  measured batches cover production traffic, and capacity is
  checked as a uniform per expert cap.
- CLI: `fde-toolkit routing-gate <config>` with exit codes
  0 promote, 2 hold, 3 reject, plus `--json`. The demo runs
  the gate on synthetic inputs and promotes. A synthetic
  example config ships under `examples/`.
- Tests: 63 new tests covering the clean promote, identity
  and architecture agreement, routing shape, balancing,
  capacity and parameter arithmetic, surfaces and placement,
  assignment accounting, dropped and dead and hot experts,
  declared recomputation, slice collapse, latency, output
  length, and error rate, and the hold paths.
- Eval: `eval/run_routing_gate_eval.py` runs 45 seeded
  synthetic families at 20 scenarios each, 900 scenarios in
  total, all as expected: clean near misses promote with no
  false positives, measured violations reject, thin or
  missing evidence holds, precedence and the undeclared
  slice documented limit are pinned. All data is synthetic;
  no model was served and no token was routed, so the counts
  describe the decision rule, not real routing quality.

## 0.20.0 - 2027-01-01

Confidence calibration promotion gate. The scheduler gate
judges how requests are batched and the checkpoint gate judges
which weights serve, but nothing decided whether a
recalibration may replace the incumbent calibration on the
same model. The mapping may be fitted on the eval cases
themselves, so the reported calibration error measures
memorization. The headline expected calibration error may be
copied from an older run or computed at a bin count nobody
declared, so it does not recompute from the records. A
constant confidence near the base rate can post a small
calibration error while ranking nothing. One slice can stay
badly overconfident while the average looks fine, and high
confidence answers can get less reliable while the average
gap improves. None of these raise an error at load time; the
deployment just thresholds, auto-approves, and abstains on a
number that does not mean what it says.

- New `fde_toolkit.calibration_gate` module.
  `evaluate_calibration_promotion` takes candidate identity,
  incumbent identity, the serving surfaces that will run the
  mapping, paired records of the same cases under both
  mappings with a confidence per side and a correctness flag,
  and a stated evaluation time, and returns promote, hold, or
  reject. Candidate and incumbent must agree on model name,
  version, and digest, tokenizer digest, and environment,
  with different configuration digests and different
  versions; a disagreement rejects.
- Mapping shape is checked before any record is read. The
  method must be named and known (temperature, platt,
  isotonic, binned); temperature must sit inside bounds
  (0.10 to 10 by default) and must not be exactly one, a
  Platt slope must be positive and not the identity mapping,
  and isotonic or binned edges must increase strictly inside
  [0, 1] with mapped values non-decreasing inside [0, 1].
  The declared ECE bin count must sit inside a band (5 to 20
  by default), where ECE cannot be shrunk by bin choice
  alone.
- Fit provenance must be disjoint from the evidence. The fit
  dataset digest must differ from the eval dataset digest,
  declared fit record ids must not overlap eval case ids,
  the fit sample must clear a minimum (500 by default), and
  the fit must predate the measurement. Fitting on the eval
  cases rejects.
- Every declared serving surface must agree with the
  candidate on environment, model digest, and tokenizer
  digest, must list the candidate method as supported, and
  must accept the declared bin count. A candidate mapping
  already resident on a surface rejects. Required surfaces
  can be named, duplicate surface names hold, and omitting
  the surface list holds.
- Only paired records pinned to the candidate and incumbent
  versions in the candidate environment count, with
  configuration digests checked when present; a digest
  disagreement rejects, and records of another version or
  environment are reported and hold. Duplicate case ids
  hold, and confidences outside [0, 1] reject.
- Declared ECE, Brier score, mean confidence, and accuracy
  must recompute from the candidate records at the declared
  bin count within a tolerance (0.002 by default). A
  headline number the records do not support rejects,
  whatever its value.
- ECE is judged by a deterministic paired bootstrap
  interval (400 resamples, fixed seed by default; records
  sharing both confidences and correctness are grouped and
  drawn from the multinomial the record bootstrap implies)
  against a ceiling (0.05 by default): an interval entirely
  past it rejects, one straddling it holds for more
  records. Maximum bin gap (0.10), signed gap (0.03), per
  slice ECE (0.08) and signed gap (0.05), Brier skill
  against the base rate (0.02), log loss skill (0.0),
  confidence AUC (0.65), confidence spread and largest
  single value share, selective coverage and covered
  accuracy at a stated threshold, high confidence error
  rate (0.15 at 0.90), and bin accuracy monotonicity must
  each clear their bound, so a near constant mapping, an
  abstaining mapping, and a mapping whose high confidence
  answers are unreliable cannot promote on the average.
- Improvement over the incumbent is paired: the bootstrap
  interval on the ECE difference must sit at or below the
  negative of a minimum improvement (0.005 by default) and
  the interval on the Brier difference at or below its
  maximum (0.0 by default). Straddling intervals hold.
  Measurement and fit recency and a rollback configuration
  equal to the incumbent close the gate.
- Wired into the package exports, the demo, and a new
  `calibration-gate` CLI subcommand (exit code 0 promote,
  2 hold, 3 reject) reading a JSON config, with a synthetic
  example config. The synthetic candidate is temperature
  scaled over 600 paired records at ECE 0.005 against 0.080
  for the uncalibrated incumbent, so the demo verdict is
  promote; every number is invented and no answer was
  scored.
- `eval/run_calibration_gate_eval.py` measures the decision
  rule on 37 seeded synthetic families at 20 scenarios each
  (740 scenarios): clean and near miss families promote
  with no false positives, measured violations reject, thin
  or missing evidence holds, and the undeclared slice
  family promotes as a documented limit. The gate cannot
  prove the correctness labels are right, that the fit ids
  supplied are the whole fit set, or that the eval slices
  cover production traffic, and ECE compares only at the
  same bin count.

## 0.19.0 - 2027-01-01

Continuous batching scheduler promotion gate. The prompt cache
gate judges a cached prefix configuration and the inference
budget gate prices a candidate against absolute budgets, but
nothing decided whether a scheduler configuration may replace
the incumbent configuration on the same model. The batched
token budget may sit below the sequence cap, so a decode step
cannot give every running sequence its one token. Without
chunked prefill, the budget may sit below the longest prompt,
so that prompt can never be prefilled in one step. With chunked
prefill, the prefill chunk may eat the budget decode needs.
The memory fraction may leave nothing for the KV cache once
weights and activation reserve are subtracted, or the declared
KV capacity and block count may not be what that arithmetic
implies, so admission is planned against blocks that do not
exist. The sequence cap may overcommit the usable cache until
the engine lives on preemptions. Swap preemption may be
configured with less swap space than one full length sequence
needs, and priority scheduling without aging may starve low
priority traffic. And the throughput gain in a launch note may
not match the paired records, because peak running sequences
cannot exceed the sequence cap, peak batched tokens cannot
exceed the token budget, resident KV tokens cannot exceed the
usable cache, and queue wait cannot exceed time to first
token. None of these raise an error at load time; the
deployment just serves slower, preempts, or starves a slice
while the config claims a speedup.

- New `fde_toolkit.scheduler_gate` module.
  `evaluate_scheduler_promotion` takes candidate identity,
  incumbent identity, the serving surfaces that will run the
  configuration, paired records of the same cases under both
  configurations, and a stated evaluation time, and returns
  promote, hold, or reject. Candidate and incumbent must agree
  on model name, version, and digest, tokenizer digest,
  environment, and maximum model length, with different
  configuration digests and different versions; a disagreement
  rejects.
- Scheduler configuration is checked as arithmetic. The
  batched token budget must cover one decode token per admitted
  sequence and, without chunked prefill, the longest declared
  prompt; with chunked prefill, the prefill chunk cap must
  leave decode room for every running sequence. The longest
  prompt plus the longest output must fit the maximum model
  length, and the block size must be a power of two inside it.
  KV capacity is recomputed from the memory fraction, total GPU
  memory, weights, activation reserve, and KV bytes per token;
  a non-positive remainder rejects, the declared capacity must
  match the recomputed capacity within a tolerance (0.01 by
  default), and the declared block count must be exactly the
  whole blocks that capacity holds. Usable capacity after the
  watermark must hold a guaranteed fraction of the sequence
  cap at full length (0.05 by default), and the sequence cap
  times the declared p95 sequence length must not overcommit
  usable capacity past a ceiling (2.0 by default). The memory
  fraction and watermark sit under ceilings (0.95 and 0.10 by
  default). Swap preemption requires swap space for one full
  length sequence, and priority scheduling requires an aging
  bound under a ceiling (300 seconds by default); unknown
  policies and preemption modes hold.
- Every declared serving surface must agree with the candidate
  on environment, model digest, and tokenizer digest, must
  state that it supports continuous batching, must accept the
  candidate sequence cap and batched token budget within its
  stated maxima, must list the candidate block size as
  supported, and must carry at least the GPU memory the
  capacity arithmetic assumed. A candidate configuration
  already resident on a surface rejects. Required surfaces can
  be named, duplicate surface names hold, and omitting the
  surface list holds.
- Only paired records pinned to the candidate and incumbent
  versions in the candidate environment count, with
  configuration digests checked when present; a digest
  disagreement rejects, and records of another version or
  environment are reported and hold. Duplicate case ids hold.
  Scheduler accounting must satisfy the cap arithmetic: peak
  running sequences at most the sequence cap, peak batched
  tokens at most the token budget, prompt plus output at most
  the maximum model length, peak resident KV tokens at most
  usable capacity, resident blocks at most the block count,
  resident blocks holding the resident tokens without
  fragmentation past one partial block per running sequence,
  queue wait at most time to first token, and time to first
  token at most total latency; a record breaking any of these
  rejects. A declared throughput gain must match the mean
  throughput ratio in the records within a tolerance (0.05 by
  default). The per record throughput ratio interval must
  clear a floor (1.05 by default), the latency ratio interval
  must sit at or below a ceiling (1.05 by default) with an
  optional absolute p95 budget, each slice latency ratio
  interval must sit at or below its own ceiling (1.10 by
  default) so one slice cannot be starved to buy the average,
  the time to first token and queue wait ratio intervals must
  sit at or below their ceilings (1.0 by default) with an
  optional p95 time to first token budget, and the preemptions
  per record interval must sit at or below its ceiling (0.10
  by default). Quality is judged by a confidence interval on
  the paired score difference against a non-inferiority margin
  (0.01 by default), overall and per slice (0.02 by default);
  a slice thinner than the slice minimum holds rather than
  passing unjudged, and required slices can be named. The
  output token ratio interval must sit inside a band (0.9 to
  1.1 by default), and the error rate delta interval must sit
  at or below its margin. The measurement must sit inside a
  maximum age (30 days by default); stale or future dated
  evidence holds. The recorded rollback configuration must be
  the incumbent configuration. A measured reject still reports
  when other evidence is missing, with every hold named next
  to it. The gate cannot prove the serving stack enforced the
  declared caps rather than merely recording them, that the KV
  bytes per token describe the attention layout actually
  loaded, that peaks were sampled at the true peak, or that
  the slices and load shape cover production traffic, and the
  module docs say so.
- CLI: `fde-toolkit scheduler-gate <config.json>` reading
  candidate, baseline, surfaces, records, evaluated_at, and
  optional thresholds; exit code 0 means promote, 2 means
  hold, 3 means reject. The demo now includes the gate over
  synthetic paired records, where it reads promote (60 pinned
  records, recomputed KV capacity 396728 tokens in 24795
  blocks, usable capacity 392752 tokens, 47 guaranteed full
  length sequences, overcommit ratio 1.334909, throughput ratio
  mean 1.25, latency ratio mean 0.85, time to first token ratio
  mean 0.8, queue wait ratio mean 0.7, preemptions per record
  mean 0.033333, quality delta mean 0.00095, candidate p95
  latency 1598.0 ms, candidate p95 time to first token 320.0
  ms, output token ratio mean 1.000023, error rate delta 0.0).
  Synthetic config example under `examples/`.
- New seeded eval, `eval/run_scheduler_gate_eval.py`: 49
  families, 40 synthetic scenarios each, seed 42. A clean
  candidate configuration promotes 40/40. A model, tokenizer,
  or context length mismatch, a token budget below the sequence
  cap or below the longest unchunked prompt, a prefill chunk
  that starves decode, memory arithmetic with no room for the
  KV cache, a declared capacity or block count the bytes do
  not imply, a watermark past its ceiling, overcommit past its
  ceiling, swap space below one full length sequence, priority
  aging past its ceiling, a surface without support, sequence
  or token budget room, block size support, or GPU memory,
  peak measurements past the caps they claim to run under,
  resident state the blocks cannot hold, queue wait past time
  to first token, a declared throughput gain the records do
  not support, no throughput gain, a latency, slice latency,
  time to first token, or queue wait regression, a preemption
  storm, a quality or slice collapse, an output length or
  error rate regression, a rollback configuration that is not
  the incumbent, a record digest mismatch, and a starving
  prefill chunk next to missing priority aging reject 40/40
  each. Missing priority aging, an unknown policy, missing
  surfaces, a quality interval straddling its margin, thin,
  unpinned, or duplicated records, a missing required slice, a
  stale measurement, and a missing rollback hold 40/40 each.
  An undeclared slice promotes 40/40 as a documented limit.
  Synthetic templates only; no model was served and no
  scheduler ran.
- 71 new unit tests; the full suite is 917 tests.

## 0.18.0 - 2027-01-01

Prompt cache promotion gate. The speculative gate judges a
draft model pairing and the inference budget gate prices a
candidate against absolute budgets, but nothing decided
whether a cached prefix configuration may replace the
incumbent configuration on the same model. The stable prefix
may sit below the minimum cacheable length, so nothing is ever
stored while the configuration claims a hit rate. The
breakpoint may leave a long unaligned tail, and reuse is block
granular, so the tail is recomputed on every request. The time
to live may outlast what a serving surface keeps, so reuse is
claimed for entries that expired. The cache may be shared
across tenants, so one tenant prefix can be read back by
another. The write price may never be repaid, because a prefix
written once and read once costs more than no cache at all.
And the hit rate and savings in a launch note may not match
the token counts in the records, because cached tokens cannot
exceed the block aligned part of the cacheable prefix, and
billed cost is arithmetic over cached, written, and uncached
tokens at the stated prices. None of these raise an error at
load time; the deployment just pays full price, or serves
state that belongs to another tenant or another model
revision.

- New `fde_toolkit.prompt_cache_gate` module.
  `evaluate_prompt_cache_promotion` takes candidate identity,
  incumbent identity, the serving surfaces that will hold the
  cache, paired records of the same cases under both
  configurations, and a stated evaluation time, and returns
  promote, hold, or reject. Candidate and incumbent must agree
  on model name, version, and digest, tokenizer digest, and
  environment, with different prefix digests and different
  versions; a disagreement rejects.
- Cache configuration is checked as arithmetic and as an
  isolation claim. The stable prefix must reach the minimum
  cacheable length, the unaligned tail past the last whole
  block must sit under a ceiling (0.05 of the prefix by
  default), and the time to live must sit under a ceiling (one
  day by default). The isolation mode must be named and known;
  a shared cache in a multi tenant deployment rejects. The
  cached input price must sit below the full input price, and
  when writing costs more than plain input, the expected reads
  per write must clear the break even read count implied by
  the three prices.
- Every declared serving surface must agree with the
  candidate on environment, model digest, and tokenizer
  digest, must state that it supports prompt caching, must
  accept the candidate prefix length within its stated
  maximum, must keep entries at least as long as the candidate
  time to live, and must hold resident cache tokens plus the
  candidate prefix inside its cache capacity. A candidate
  prefix already resident on a surface rejects. Required
  surfaces can be named, duplicate surface names hold, and
  omitting the surface list holds.
- Only paired records pinned to the candidate and incumbent
  versions in the candidate environment count, with prefix
  digests checked when present; a digest disagreement rejects,
  and records of another version or environment are reported
  and hold. Duplicate case ids hold. Token accounting must
  satisfy the cache arithmetic: cached plus uncached equals
  prompt tokens, cache write tokens at most the uncached
  tokens, cacheable prefix at most the prompt, cached tokens
  at most the block aligned part of the cacheable prefix, and
  no cached reads from a prefix below the minimum cacheable
  length; a record breaking any of these rejects. A record
  reading cached tokens must name the candidate cache
  namespace and an entry age inside the time to live; another
  namespace or an expired entry rejects, and a missing
  namespace or age holds. The declared candidate input cost
  must match the cost recomputed from the token counts at the
  stated prices within a tolerance (0.02 of the recomputed
  cost by default), and a declared hit rate must match the
  aggregate cached share of prompt tokens within a tolerance
  (0.05 by default). The per record cache hit rate interval
  must clear a floor (0.30 by default) and the per record
  input cost savings fraction interval must clear a floor
  (0.10 by default). Quality is judged by a confidence
  interval on the paired score difference against a
  non-inferiority margin (0.01 by default), overall and per
  slice (0.02 by default); a slice thinner than the slice
  minimum holds rather than passing unjudged, and required
  slices can be named. The latency ratio interval must sit at
  or below a speedup ceiling (0.98 by default) with an
  optional absolute p95 budget, the output token ratio
  interval must sit inside a band (0.9 to 1.1 by default), and
  the error rate delta interval must sit at or below its
  margin. The measurement must sit inside a maximum age (30
  days by default); stale or future dated evidence holds. The
  recorded rollback prefix must be the incumbent prefix. A
  measured reject still reports when other evidence is
  missing, with every hold named next to it. The gate cannot
  prove the cached state came from the prefix its digest
  names, that the namespace was enforced by the serving stack
  rather than merely recorded, or that the slices cover
  production traffic, and the module docs say so.
- CLI: `fde-toolkit prompt-cache-gate <config.json>` reading
  candidate, baseline, surfaces, records, evaluated_at, and
  optional thresholds; exit code 0 means promote, 2 means
  hold, 3 means reject. The demo now includes the gate over
  synthetic paired records, where it reads promote (60 pinned
  records, aggregate cache hit rate 0.767424, hit rate mean
  0.768607, input cost savings fraction mean 0.690145, break
  even reads per write 0.277778, unaligned fraction 0.0,
  quality delta mean 0.00095, latency ratio mean 0.8,
  candidate p95 latency 1344.0 ms, output token ratio mean
  1.000023, error rate delta 0.0). Synthetic config example
  under `examples/`.
- New seeded eval, `eval/run_prompt_cache_gate_eval.py`: 41
  families, 40 synthetic scenarios each, seed 42. A clean
  candidate prefix promotes 40/40. A model or tokenizer
  mismatch, a prefix below the minimum cacheable length, an
  unaligned tail past its ceiling, a time to live past its
  ceiling, a shared cache in a multi tenant deployment, a
  cached price that saves nothing, expected reads below the
  pricing break even, a surface without support, prefix room,
  time to live room, or cache capacity, token accounting that
  cannot describe the request, cached tokens past the block
  aligned prefix or below the minimum cacheable length, a read
  from another namespace, an expired entry read, a declared
  cost or hit rate the records do not support, low hit rate,
  no cost savings, a quality or slice collapse, no speedup, an
  output length or error rate regression, a rollback prefix
  that is not the incumbent, a record digest mismatch, and a
  shared cache next to a missing namespace reject 40/40 each.
  A missing namespace, an unknown isolation mode, missing
  surfaces, a quality interval straddling its margin, thin,
  unpinned, or duplicated records, a missing required slice, a
  stale measurement, and a missing rollback hold 40/40 each. An
  undeclared slice promotes 40/40 as a documented limit.
  Synthetic templates only; no model was served and no cache
  was read.
- 51 new unit tests; the full suite is 846 tests.

## 0.17.0 - 2026-12-31

Speculative decoding promotion gate. The quantization gate
judges a compressed artifact and the adapter gate judges a
LoRA style adapter, but nothing decided whether a draft model
may replace the incumbent draft on the same target model. The
draft may have been trained for a different target revision,
so acceptance collapses. Its vocabulary may not match the
target vocabulary, so a proposed token id names a different
token on each side of verification. Its context may be shorter
than the target context, so long requests fall back while the
version string claims the pairing. The verification mode may
not preserve the target distribution, because unverified draft
output, or greedy match applied to sampled output, serves
tokens the target never agreed to. The draft may be nearly
target sized, the draft length may exceed what a surface was
started with, target plus draft plus reserved cache may not
fit the device, and the acceptance rate in a launch note may
not match the proposed and accepted counts in the records.
None of these raise an error at load time; the deployment
just serves slower, or serves a different distribution than
the target model name promises.

- New `fde_toolkit.speculative_gate` module.
  `evaluate_speculative_promotion` takes candidate identity,
  incumbent identity, the serving surfaces that will load the
  pairing, paired records of the same cases under both drafts,
  and a stated evaluation time, and returns promote, hold, or
  reject. Candidate and incumbent must agree on target model
  name, version, and digest, tokenizer digest, target
  parameter count, target vocabulary size, target context
  length, and environment, with different draft digests and
  different versions; a disagreement rejects. The candidate
  must name the target digest it was trained for, and it must
  be the serving target digest.
- Pairing configuration is checked as arithmetic and as a
  distribution claim. Draft vocabulary must equal target
  vocabulary, draft context must cover the target context or
  a stated required context, the draft parameter fraction of
  the target must sit under a ceiling (0.25 by default), and
  the number of speculative tokens per step must sit under a
  ceiling (16 by default). Sampling mode and verification
  mode must be named and known; unverified verification
  rejects, and greedy match verification under sampling
  rejects because sampled output needs rejection sampling to
  preserve the target distribution. Target weight bytes plus
  draft weight bytes plus reserved cache bytes must fit the
  device memory budget with a headroom fraction to spare
  (0.05 by default).
- Every declared serving surface must agree with the
  candidate on environment, target model digest, and
  tokenizer digest, must state that it supports speculative
  decoding, must accept the candidate draft length within its
  stated maximum, and must hold resident bytes after the swap
  inside its memory budget. A candidate draft already
  resident on a surface rejects. Required surfaces can be
  named, duplicate surface names hold, and omitting the
  surface list holds.
- Only paired records pinned to the candidate and incumbent
  versions in the candidate environment count, with draft
  digests checked when present; a digest disagreement
  rejects, and records of another version or environment are
  reported and hold. Duplicate case ids hold. Acceptance
  counts must satisfy the speculation arithmetic: accepted
  at most proposed, proposed at most draft length times
  verification steps, output at most accepted plus one bonus
  or correction token per step, and steps at most output; a
  record breaking any of these rejects. The per record
  acceptance rate interval must clear a floor (0.30 by
  default), and a declared acceptance rate must match the
  aggregate rate in the records within a tolerance (0.05 by
  default). Quality is judged by a confidence interval on
  the paired score difference against a non-inferiority
  margin (0.01 by default), overall and per slice (0.02 by
  default); a slice thinner than the slice minimum holds
  rather than passing unjudged, and required slices can be
  named. The latency ratio interval must sit at or below a
  speedup ceiling (0.98 by default, since a draft swap that
  does not speed serving up has no reason to promote) with an
  optional absolute p95 budget, the output token ratio
  interval must sit inside a band (0.9 to 1.1 by default),
  and the error rate delta interval must sit at or below its
  margin. The measurement must sit inside a maximum age (30
  days by default); stale or future dated evidence holds.
  The recorded rollback draft must be the incumbent draft. A
  measured reject still reports when other evidence is
  missing, with every hold named next to it. The gate cannot
  prove verification actually ran in the stated mode, that
  acceptance counts were counted the same way on every
  surface, or that the slices cover production traffic, and
  the module docs say so.
- CLI: `fde-toolkit speculative-gate <config.json>` reading
  candidate, baseline, surfaces, records, evaluated_at, and
  optional thresholds; exit code 0 means promote, 2 means
  hold, 3 means reject. The demo now includes the gate over
  synthetic paired records, where it reads promote (60 pinned
  records, draft parameter fraction 0.125, aggregate
  acceptance rate 0.381353, mean tokens per verification
  step 2.880952, memory headroom fraction 0.1875, quality
  delta mean 0.00195, latency ratio mean 0.72, candidate p95
  latency 1209.6 ms, output token ratio mean 0.999988, error
  rate delta 0.0). Synthetic config example under
  `examples/`.
- New seeded eval, `eval/run_speculative_gate_eval.py`: 40
  families, 40 synthetic scenarios each, seed 42. A clean
  candidate draft promotes 40/40. A target or tokenizer
  mismatch, a draft trained for another target, a vocabulary
  or context mismatch, a draft too large for the target, a
  draft length past its ceiling, unverified verification,
  greedy match under sampling, memory past the budget or its
  headroom floor, a surface without support, draft length
  room, or memory room, acceptance counts that cannot
  describe the run, a declared acceptance rate the records do
  not support, low acceptance, a quality or slice collapse,
  no speedup, an output length or error rate regression, a
  rollback draft that is not the incumbent, a record digest
  mismatch, and an unverified pairing next to a missing
  trained-for digest reject 40/40 each. A missing trained-for
  digest, an unknown verification mode, missing surfaces, a
  quality interval straddling the margin, thin or unpinned
  records, duplicate case ids, a missing required slice, a
  stale measurement, and a missing rollback record hold
  40/40 each. An undeclared slice promotes 40/40, pinning the
  documented limit. Synthetic templates only; counts describe
  the decision rule, not real drafts. No model was served for
  this eval, and no family here can measure whether the
  scores mean anything or verification ran in the stated
  mode.

## 0.16.0 - 2026-12-31

Adapter promotion gate. The checkpoint gate judges a fine-tuned
checkpoint and the quantization gate judges a compressed
artifact, but nothing decided whether a LoRA style adapter may
replace the incumbent adapter on the same base model. The
adapter may have been trained against a different base revision
or tokenizer, so it loads cleanly and steers weights it never
saw. Its rank may exceed the maximum rank a serving surface was
started with, so that surface refuses it or serves without it.
Alpha and rank may imply a scale the training run never used,
because a config was copied from another adapter. The declared
trainable count may not match the bytes in the file, or may be
a large fraction of the base model. Training may contain the
eval cases, quality may hold on average while one slice
collapses, the unmerged adapter may add latency on every token,
and every surface may already hold as many resident adapters as
its memory budget allows. None of these raise an error at
training time; the deployment just serves worse.

- New `fde_toolkit.adapter_gate` module.
  `evaluate_adapter_promotion` takes candidate identity,
  incumbent identity, the serving surfaces that will load the
  candidate, paired records of the same cases under both
  adapters, and a stated evaluation time, and returns promote,
  hold, or reject. Candidate and incumbent must agree on base
  model name, version, and digest, tokenizer digest, base
  parameter count, and environment, with different adapter
  digests and different versions; a disagreement rejects. A
  candidate marked merged rejects, because a merged artifact is
  a checkpoint, not an adapter, and rank, slot, and surface
  checks do not describe it.
- Configuration and size are checked as arithmetic. Rank and
  alpha must be positive, the scaling mode must be named
  (standard alpha over rank, or rank stabilized alpha over the
  square root of rank), a declared scale must match the scale
  the stated alpha, rank, and mode imply, and the effective
  scale must sit under a ceiling (8 by default). Target
  modules must be known names with no duplicates; an unknown
  name holds, because a typo trains nothing and a custom module
  cannot be verified. Dropout must sit in [0, 1) and the bias
  mode must be known. Declared adapter bytes must sit within a
  band (0.75 to 1.4 by default) around trainable parameter
  count times bytes per parameter at the stated precision, and
  the trainable fraction of the base model must sit under a
  ceiling (0.05 by default).
- Training provenance must be named and clean. The training
  dataset digest must differ from the eval dataset digest and
  training record ids must not overlap the paired eval cases;
  overlap rejects, missing provenance holds. The recorded
  rollback adapter must be the incumbent adapter; a missing
  rollback record holds and a different one rejects.
- Every declared serving surface must agree with the candidate
  on environment, base model digest, and tokenizer digest,
  must accept the candidate rank within its stated maximum
  rank, and must have room for the swap: a free adapter slot or
  the incumbent resident, and resident adapter bytes after the
  swap inside the stated memory budget. A candidate already
  resident on a surface rejects. Required surfaces can be
  named, duplicate surface names hold, and omitting the surface
  list holds.
- Only paired records pinned to the candidate and incumbent
  versions in the candidate environment count, with adapter
  digests checked when present; a digest disagreement rejects,
  and records of another version or environment are reported
  and hold. Duplicate case ids hold. Quality is judged by a
  confidence interval on the paired score difference against a
  non-inferiority margin (0.01 by default), overall and per
  slice (0.02 by default); a slice thinner than the slice
  minimum holds rather than passing unjudged, and required
  slices can be named. The latency ratio interval must sit at
  or below a ceiling (1.10 by default, since an unmerged
  adapter pays overhead on every token) with an optional
  absolute p95 budget, the output token ratio interval must
  sit inside a band (0.9 to 1.1 by default), and the error rate
  delta interval must sit at or below its margin. The
  measurement must sit inside a maximum age (30 days by
  default); stale or future dated evidence holds. A measured
  reject still reports when other evidence is missing, with
  every hold named next to it. The gate cannot prove the
  adapter was actually applied when the records ran, that the
  target modules exist in the base architecture beyond being
  known names, or that the slices cover production traffic;
  the trainable count is checked against file size and base
  size, not recomputed from layer widths, and the module docs
  say so.
- CLI: `fde-toolkit adapter-gate <config.json>` reading
  candidate, baseline, surfaces, records, evaluated_at, and
  optional thresholds; exit code 0 means promote, 2 means hold,
  3 means reject. The demo now includes the gate over synthetic
  paired records, where it reads promote (60 pinned records,
  effective scale 2.0, trainable fraction 0.00525, declared to
  theoretical size 1.0476, quality delta mean 0.00395, latency
  ratio mean 1.02, candidate p95 latency 1326.0 ms, output
  token ratio mean 1.000033, error rate delta 0.0). Synthetic
  config example under `examples/`.
- New seeded eval, `eval/run_adapter_gate_eval.py`: 36
  families, 40 synthetic scenarios each, seed 42. A clean rank
  16 candidate promotes 40/40. A base digest or tokenizer
  mismatch, a merged candidate, a declared scale mismatch, an
  effective scale past its ceiling, dropout outside its range,
  a declared size too small or carrying too much overhead, a
  trainable fraction past its ceiling, training digest or
  record leakage, a surface rank limit, missing slot, memory
  budget, or base disagreement, a quality or slice collapse, a
  latency, output length, or error rate regression, a rollback
  adapter that is not the incumbent, a record digest mismatch,
  and training leakage next to a missing merged flag reject
  40/40 each. A missing merged flag, an unknown target module,
  missing training provenance, missing surfaces, a quality
  interval straddling the margin, thin or unpinned records,
  duplicate case ids, a missing required slice, a stale
  measurement, and a missing rollback record hold 40/40 each.
  An undeclared slice promotes 40/40, pinning the documented
  limit. Synthetic templates only; counts describe the decision
  rule, not real adapters. No adapter was trained or served for
  this eval, and no family here can measure whether the scores
  mean anything or the adapter was applied when records ran.
- Test suite grows from 703 to 746 tests.

## 0.15.0 - 2026-12-31

Quantization promotion gate. The inference budget gate prices a
candidate against absolute budgets, but nothing decided whether
a compressed artifact may replace the full precision baseline it
was derived from. The artifact may come from a different base
model or tokenizer, so the comparison measures a model swap.
The declared size may not match the stated bit width and
parameter count, so the saving is a label. Calibration may have
run on the eval set itself, so the quality number is memorized,
or on too few samples to set scales. Quality may hold on
average while one slice collapses, output may get longer and
eat the latency win, and peak memory may fill the device once
activations and cache are counted. None of these raise an
error at load time; the model just serves worse.

- New `fde_toolkit.quantization_gate` module.
  `evaluate_quantization_promotion` takes candidate identity,
  baseline identity, paired records of the same cases on both
  artifacts, and a stated evaluation time, and returns promote,
  hold, or reject. Candidate and baseline must agree on base
  model name, version, and digest, tokenizer digest, parameter
  count, and environment, with different artifact digests; a
  disagreement rejects, because a comparison across different
  weights says nothing about quantization. Candidate bits must
  sit below baseline bits, a named method must match the bit
  width its name carries, and a sub-8-bit candidate must state
  its group size.
- Size is checked as arithmetic, not as a label. Declared
  candidate weight bytes must sit within a band (0.75 to 1.4
  by default) around parameter count times bits over eight;
  below the floor the artifact cannot hold the stated weights,
  above the ceiling overhead has eaten the compression. The
  realized compression ratio must clear a floor (1.5 by
  default), peak memory on both sides must exceed the weight
  bytes it claims to hold, the peak memory ratio must clear a
  ceiling (0.8 by default), and when device memory is declared
  the candidate peak must fit inside a headroom fraction (0.9
  by default) instead of planning to fill the device exactly.
- Calibration must be named and clean. Methods that set scales
  from data need a calibration dataset digest and a sample
  count at or above a floor (128 by default); too few holds.
  A calibration digest equal to the eval dataset digest, or
  calibration record ids overlapping the paired eval cases,
  rejects: the quality evidence set the scales it is judged
  by. Dynamic int8 is exempt, since it computes scales at
  runtime. The recorded rollback artifact must be the baseline
  artifact; a missing rollback record holds and a different
  one rejects.
- Only paired records pinned to the candidate and baseline
  versions in the candidate environment count, with artifact
  digests checked when present; a digest disagreement rejects,
  and records of another version or environment are reported
  and ignored. Quality is judged by a confidence interval on
  the paired score difference against a non-inferiority margin
  (0.01 by default), overall and per slice (0.02 by default);
  a slice thinner than the slice minimum holds rather than
  passing unjudged, and required slices can be named. The
  latency ratio interval must sit at or below a ceiling (1.05
  by default) with an optional absolute p95 budget, the output
  token ratio interval must sit inside a band (0.9 to 1.1 by
  default), and the error rate delta interval must sit at or
  below its margin. The measurement must sit inside a maximum
  age (30 days by default); stale or future dated evidence
  holds. A measured reject still reports when other evidence
  is missing, with every hold named next to it. The gate
  cannot prove the records ran on the hardware the memory
  numbers describe, that the slices cover production traffic,
  or that the scores mean anything beyond their supplied zero
  to one scale; the module docs say so.
- CLI: `fde-toolkit quantization-gate <config.json>` reading
  candidate, baseline, records, evaluated_at, and optional
  thresholds; exit code 0 means promote, 2 means hold, 3 means
  reject. The demo now includes the gate over synthetic paired
  records, where it reads promote (60 pinned records,
  compression ratio 3.4783, declared to theoretical size 1.15,
  peak memory ratio 0.3421, quality delta mean -0.00205,
  latency ratio mean 0.72, candidate p95 latency 936.0 ms,
  output token ratio mean 1.000033, error rate delta 0.0).
  Synthetic config example under `examples/`.
- New seeded eval, `eval/run_quantization_gate_eval.py`: 30
  families, 40 synthetic scenarios each, seed 42. A clean int4
  candidate promotes 40/40. A base digest, tokenizer, or
  parameter mismatch, a method and bit width disagreement, a
  declared size too small or carrying too much overhead, a
  peak memory ratio or device memory fraction past its bound,
  calibration digest or record leakage, a quality or slice
  collapse, a latency, output length, or error rate
  regression, a rollback artifact that is not the baseline, a
  record digest mismatch, and calibration leakage next to a
  missing group size reject 40/40 each. A missing group size,
  thin or unnamed calibration, a quality interval straddling
  the margin, thin or unpinned records, duplicate case ids, a
  missing required slice, a stale measurement, and a missing
  rollback record hold 40/40 each. An undeclared slice
  promotes 40/40, pinning the documented limit. Synthetic
  templates only; counts describe the decision rule, not real
  quantization. No model was quantized and no GPU was measured
  for this eval, and no family here can measure whether the
  scores mean anything or the memory numbers came from the
  target hardware.
- Test suite grows from 648 to 703 tests.

## 0.14.0 - 2026-12-31

Tokenizer and chat template pinning gate. The checkpoint gate
checks that a fine-tuned checkpoint kept its baseline tokenizer,
but nothing checked the serving stack around the weights. One
surface loads the tokenizer from a floating revision, so the
vocabulary under a pinned model version changes when the upstream
repo moves. Another renders prompts with a chat template from a
different release, so the model sees role markers it was never
trained with. A generation config names stop tokens that never
include the token the model emits to finish, or a surface
advertises a longer context than the model supports and long
requests truncate instead of failing. None of these raise an
error in most serving stacks; the output just gets worse.

- New `fde_toolkit.tokenizer_gate` module.
  `evaluate_tokenizer_pinning` takes model identity, the surfaces
  that serve it, a golden probe ledger of actually tokenizing
  golden prompts on those surfaces, and a stated evaluation time,
  and returns ready, hold, or not ready. The model must name a
  version and environment, a tokenizer name, version, and pinned
  revision, SHA-256 digests of the tokenizer files and the chat
  template, a vocabulary size, and an end of sequence token id
  inside the vocabulary. A floating revision such as main or
  latest is not ready, because the pairing can change without a
  deploy. The declared stop token ids must include the end of
  sequence id; a stop set without it is not ready, because
  generation would run past the token the model emits to finish.
- Every declared surface must agree with the model identity on
  model name and version, environment, tokenizer name, version,
  and revision, both digests, vocabulary size, declared special
  token ids, and the stop token set. A disagreement is not
  ready, because surfaces that tokenize the same prompt
  differently are different models as far as the weights are
  concerned. A surface advertising a context past the model
  maximum is not ready; an optional required context floor
  rejects a surface below it and holds one that declares no
  context. Required surfaces can be named, duplicate surface
  names hold, and omitting or emptying the surface list holds.
- Only probes pinned to the exact model name, version, and
  environment count, with both digests checked when present; a
  probe whose digests disagree with the identity is not ready,
  because it exercised a different pairing than the one being
  judged. Probes of another model, version, or environment are
  reported and ignored, so a staging probe cannot vouch for
  production. The success rate over pinned probes is judged by a
  Wilson interval against a floor (0.5 by default): the whole
  interval at or above the floor passes, entirely below it is
  not ready, and straddling it holds, so three clean probes hold
  under the defaults instead of reading as proof. The latest
  pinned probe must have succeeded; a latest failure or partial
  probe is not ready even when older probes passed. Duplicate
  probe ids hold.
- Golden output is checked, not just probe outcomes. A pinned
  probe recording both the expected and the observed digest of
  the golden token ids must show them equal; a mismatch is not
  ready even when the probe reports success. The latest
  successful probe must record that digest pair, the observed end
  of sequence id, and the observed vocabulary size, and the
  observed values must match the identity; it must also name the
  surfaces it verified, covering every declared surface. A
  successful probe that lists failed surfaces is not ready. The
  latest pinned probe must sit inside a maximum age (30 days by
  default) at the stated evaluation time; a stale probe holds
  until the pairing is probed again, and a future dated probe
  holds because the clocks disagree. An optional required
  environment must match the model and the latest probe. A
  measured not ready still reports when other evidence is
  missing, and the reasons list names every hold next to it. The
  gate cannot prove the probes ran where the records claim, that
  the surface list names every place the model is served, or
  that the pinned pairing is the right one for the weights; a
  pairing can be consistently wrong, and the module docs say so.
- CLI: `fde-toolkit tokenizer-gate <config.json>` reading model,
  surfaces, probes, evaluated_at, and optional thresholds; exit
  code 0 means ready, 2 means hold, 3 means not ready. The demo
  now includes the gate over a synthetic probe ledger, where it
  reads ready (six pinned probes, success interval 0.610 to
  1.000, observed golden digest, end of sequence id, and
  vocabulary matching the identity on all three surfaces).
  Synthetic config example under `examples/`.
- New seeded eval, `eval/run_tokenizer_gate_eval.py`: 36
  families, 40 synthetic scenarios each, seed 42. A clean pinned
  pairing reads ready 40/40. A floating model or surface
  revision, a surface revision, tokenizer digest, template
  digest, model version, environment, vocabulary, end of
  sequence, or stop token disagreement, stop tokens without the
  end of sequence id, an end of sequence id outside the
  vocabulary, a context past the model maximum or below the
  floor, a probe digest mismatch, a latest failed or partial
  probe, repeated failures, a golden token digest mismatch, an
  observed end of sequence or vocabulary mismatch, a success
  with failed surfaces, and a floating revision next to a missing
  digest read not ready 40/40 each. A missing or malformed
  digest, omitted or duplicated surfaces, an unpinned ledger,
  three clean probes on a straddling interval, a missing golden
  digest, an unverified surface, a stale or future dated latest
  probe, and duplicate probe ids hold 40/40 each. An undeclared
  surface reads ready 40/40, pinning the documented limit.
  Synthetic templates only; counts describe the decision rule,
  not real tokenizers, and no family here can measure a pairing
  that is consistently wrong, since every template starts from
  the same synthetic pairing.
- Test suite grows from 584 to 648 tests.

## 0.13.0 - 2026-12-31

Feature flag and kill switch readiness gate. The rollback gate
decides whether a recorded target can be restored, but the lever
teams reach for first is usually a flag flip, and that lever
fails in its own quiet ways. A surface may read the flag only at
startup, cache it longer than the incident budget allows, fall
back to the enabled state when the flag service is unreachable,
or read the same flag name in a different environment. The flag
itself may have no owner, no expiry date, a default that enables
the candidate, or a safe state equal to the enabled state. Each
of those is discovered during the incident if nobody checks
before the candidate serves traffic.

- New `fde_toolkit.flag_gate` module.
  `evaluate_flag_readiness` takes flag identity, the surfaces
  that read the flag, a drill ledger of actually flipping it to
  the safe state, and a stated evaluation time, and returns
  ready, hold, or not ready. The flag must name an environment,
  a configuration digest, and an owner by default, carry an
  expiry date after the evaluation time, and declare distinct
  enabled and safe states with the default state equal to the
  safe state, so a flag service outage cannot serve the
  candidate. An expired flag is not ready, because a stale flag
  sweep may remove the kill switch; a missing owner or expiry
  holds.
- Every declared surface must read this flag, in this
  environment, with a matching configuration digest when one is
  recorded. A surface that reads the flag only at startup is not
  ready, because flipping the flag cannot reach it without a
  restart. A cached surface must declare a cache lifetime inside
  the propagation budget; a longer cache is not ready, because
  the flip cannot arrive in time while the cache holds the old
  value. A fallback state that is not the safe state is not
  ready. Required surfaces can be named, duplicate surface names
  hold, and omitting or emptying the surface list holds.
- Only drills pinned to the exact flag name and environment
  count, with the configuration digest checked when present;
  drills of another flag or environment are reported and
  ignored, so a staging flip cannot vouch for production. The
  success rate over pinned drills is judged by a Wilson interval
  against a floor (0.5 by default): the whole interval at or
  above the floor passes, entirely below it is not ready, and
  straddling it holds, so three clean drills hold under the
  defaults instead of reading as proof. The latest pinned drill
  must have succeeded; a latest failure or partial flip is not
  ready even when older drills passed. Duplicate drill ids
  hold.
- Propagation reads the tail of the ledger: the slowest
  successful pinned flip, not the fastest and not the mean, is
  judged against the budget (300 seconds by default), because an
  incident pays the slow flip. The latest pinned drill must sit
  inside a maximum age (30 days by default) at the stated
  evaluation time; a stale drill holds until the switch is
  flipped again, and a future dated drill holds because the
  clocks disagree. An optional required environment must match
  the flag and the latest drill. The latest successful drill
  must report the observed state after the flip, and that state
  must be the safe state; it must also name the surfaces it
  verified, covering every declared surface. A successful drill
  that lists failed surfaces is not ready. A measured not ready
  still reports when other evidence is missing, and the reasons
  list names every hold next to it. The gate cannot prove the
  drills ran where the records claim, that the surface list
  names every reader, or that the safe state is itself healthy;
  the module docs say so.
- CLI: `fde-toolkit flag-gate <config.json>` reading flag,
  surfaces, drills, evaluated_at, and optional thresholds; exit
  code 0 means ready, 2 means hold, 3 means not ready. The demo
  now includes the gate over a synthetic drill ledger, where it
  reads ready (six pinned drills, slowest flip 118 seconds
  inside the 300 second budget, success interval 0.610 to
  1.000). Synthetic config example under `examples/`.
- New seeded eval, `eval/run_flag_gate_eval.py`: 29 families, 40
  synthetic scenarios each, seed 42. A clean pinned ledger reads
  ready 40/40. A startup-only surface, a cache longer than the
  budget, a non-safe fallback or default, a safe state equal to
  the enabled state, an expired flag, a surface reading another
  flag or environment, a surface or drill digest disagreement, a
  latest failed or partial drill, repeated failures, a slowest
  flip over budget, an observed enabled state, a success with
  failed surfaces, and a startup-only surface next to a missing
  owner read not ready 40/40 each. A cached surface without a
  cache lifetime, a missing owner or expiry, omitted surfaces,
  an unpinned ledger, three clean drills on a straddling
  interval, a stale or future dated latest drill, an unverified
  surface, and duplicate drill ids hold 40/40 each. An
  undeclared reader reads ready 40/40, pinning the documented
  limit. Synthetic templates only; counts describe the decision
  rule, not real flags.
- Test suite grows from 527 to 584 tests.

## 0.12.0 - 2026-12-30

Rollback readiness gate. The promotion gates record a rollback
target before a candidate ships, but recording a target is not the
same as being able to roll back. The target artifact may have been
deleted by a retention policy, the rehearsal on file may restore a
different pair of versions than the one about to ship, the restore
may take longer than the incident budget allows, and the candidate
may write state the incumbent cannot read. Each of those is
discovered during the incident if nobody checks before the
promotion.

- New `fde_toolkit.rollback_gate` module.
  `evaluate_rollback_readiness` takes candidate, incumbent, and
  rollback target identity, the state changes the candidate makes,
  a rehearsal ledger of actually restoring the target from the
  candidate, and a stated evaluation time, and returns ready, hold,
  or not ready. Candidate, incumbent, and target must agree on kind
  and name, the candidate version must sort after the incumbent,
  and the target must be the incumbent (relaxable for a deliberate
  rollback past it), never the candidate itself. A candidate
  carrying the incumbent version with a different digest rejects as
  an in-place mutation, because there is no version left to roll
  back to. Digests are required by default, and a target digest
  that disagrees with the incumbent digest is not ready. A target
  reported unavailable is not ready; a missing availability
  declaration holds.
- State changes are declared with a reversibility class.
  Reversible changes pass. Compensating and irreversible changes
  pass only with a verified compensation, such as a snapshot
  restore that was itself rehearsed. An irreversible change with
  no verified compensation is not ready, because restoring the
  artifact cannot undo it. An unknown or missing class holds, and
  omitting the list holds, while an empty list is the positive
  claim that the candidate changes no state. Required state
  changes can be named, and duplicate names hold.
- Only rehearsals pinned to the candidate version as the source
  and the target version as the destination count, with digests
  checked when present; rehearsals of other pairs are reported and
  ignored, so an older successful restore cannot vouch for this
  promotion. The success rate over pinned rehearsals is judged by
  a Wilson interval against a floor (0.5 by default): the whole
  interval at or above the floor passes, entirely below it is not
  ready, and straddling it holds, so three clean rehearsals hold
  under the defaults instead of reading as proof. The latest
  pinned rehearsal must have succeeded; a latest failure or partial
  restore is not ready even when older rehearsals passed. Duplicate
  rehearsal ids hold.
- Restore time reads the tail of the ledger: the slowest
  successful pinned restore, not the fastest and not the mean, is
  judged against the budget (900 seconds by default), because an
  incident pays the slow restore. The latest pinned rehearsal must
  sit inside a maximum age (30 days by default) at the stated
  evaluation time; a stale rehearsal holds until the restore is
  rehearsed again, and a future dated rehearsal holds because the
  clocks disagree. An optional required environment must match the
  latest rehearsal. The latest successful rehearsal carries named
  smoke checks: required checks must be present, a failed required
  check is not ready, and the exact pass fraction must clear its
  floor (all of them by default). Data loss above the allowance
  (zero by default) on any pinned rehearsal is not ready, and a
  missing count holds. A measured not ready still reports when
  other evidence is missing, and the reasons list names every hold
  next to it. The gate cannot prove the rehearsals ran where the
  records claim, that the smoke checks cover what production
  needs, or that the state change list is complete; the module
  docs say so.
- CLI: `fde-toolkit rollback-gate <config.json>` reading
  candidate, incumbent, rollback target, state changes, rehearsals,
  evaluated_at, and optional thresholds; exit code 0 means ready,
  2 means hold, 3 means not ready. The demo now includes the gate
  over a synthetic rehearsal ledger, where it reads ready (six
  pinned rehearsals, slowest restore 640 seconds inside the 900
  second budget, success interval 0.610 to 1.000). Synthetic config
  example under `examples/`.
- New seeded eval, `eval/run_rollback_gate_eval.py`: 25 families,
  40 synthetic scenarios each, seed 42. A clean pinned ledger reads
  ready 40/40. A deleted target, target equal to the candidate, an
  in-place mutation, target digest disagreement, an uncompensated
  irreversible change, a latest failed or partial rehearsal,
  repeated failures, a slowest restore over budget, data loss, a
  failed required smoke check, a rehearsal digest mismatch, and a
  deleted target next to missing smoke evidence read not ready
  40/40 each. Undeclared availability, an unverified compensating
  change, omitted state changes, an unpinned ledger, three clean
  rehearsals on a straddling interval, a stale or future dated
  latest rehearsal, the wrong environment, a missing required
  smoke check, and duplicate rehearsal ids hold 40/40 each. A
  candidate declaring no state changes reads ready 40/40, pinning
  the documented limit. Synthetic templates only; counts describe
  the decision rule, not real restores.
- Test suite grows from 470 to 527 tests.

## 0.11.0 - 2026-12-30

Embedding and index promotion gate. The RAG eval scores retrieval
quality, and the prompt gate decides whether a prompt version may
replace the incumbent. Neither decides the index question that
breaks retrieval quietly: may a new embedding model or index
version take over, given who writes documents into it, who reads
queries from it, how much of the corpus has been re-embedded, and
what recall did on judged queries? Index failures are mostly
agreement failures. A writer embedding documents with one model
while the reader embeds queries with another returns neighbours
that mean nothing and raises no error in most vector stores.

- New `fde_toolkit.embedding_gate` module.
  `evaluate_embedding_promotion` takes candidate and incumbent
  index identity (index name and version, embedding model,
  dimension, normalization, distance metric), writer and reader
  declarations, pinned recall evidence, backfill coverage, probe
  vectors read back from the candidate index, and a rollback
  target, and returns promote, hold, or reject. Candidate and
  incumbent must name the same index, and a changed model,
  dimension, normalization, or metric under the incumbent version
  rejects as an in-place mutation, because an embedding space
  swapped in place leaves no record of the change. A version that
  sorts before the incumbent rejects as a downgrade labelled as a
  promotion.
- Writer and reader agreement is checked field by field against
  the candidate: index version, embedding model, dimension,
  normalization, and distance metric, with common aliases accepted
  (`l2` and `unit_length` for unit normalization, `dot` and
  `inner_product` for dot product). A measured disagreement
  rejects, because mixed embedding spaces do not get better with
  more traffic. A missing declaration or field holds.
- Backfill coverage holds instead of rejecting: indexed documents
  against the expected corpus count must clear a floor (0.99 by
  default) and the stale fraction must stay under a cap (0.01 by
  default), because an unfinished re-embedding can finish, while
  promoting before it does silently drops the unindexed tail from
  results. Inconsistent counts and a missing stale count hold.
- Probe vectors turn declared settings from claims into evidence.
  Each vector must match the declared dimension, hold finite
  values, and not be a zero vector; under a unit normalization
  claim, norms must sit within a tolerance of 1, with a
  configurable violation fraction allowance. Violations reject.
  A missing or undersized probe sample and repeated document ids
  hold. Norm statistics are reported either way.
- Recall evidence is pinned to the candidate and incumbent index
  versions and the candidate embedding model, so recall measured
  on another index rejects and unpinned evidence holds. Each suite
  carries a depth k, an optional slice, and candidate and
  incumbent sides with a sample size plus hit counts or a recall
  score with an interval. Hit counts get a Wilson interval from
  the gate; a supplied interval must state its confidence, contain
  its score, and not claim precision far beyond what the sample
  size supports. Regression is a non-inferiority test per suite
  and slice against a stated tolerance: the whole interval for
  the change inside the tolerance passes, entirely beyond it
  rejects, and straddling it holds for a larger judged set. An
  optional absolute candidate recall floor works the same way.
  Duplicate suite records, a missing required suite, and
  undersized samples hold.
- The rollback target is recorded before promotion, normally the
  incumbent index kept readable. No target holds; a target that
  is the candidate version or another index rejects, and
  `require_rollback_is_incumbent` tightens the target to the
  incumbent exactly. A measured violation rejects even when other
  evidence is missing, and the reasons list names every hold next
  to the rejection. The gate cannot prove the declarations
  describe the deployed code, that the probe sample came from the
  whole index rather than one healthy shard, or that the judged
  queries resemble production queries; the module docs say so.
- CLI: `fde-toolkit embedding-gate <config.json>` reading
  candidate, incumbent, writer, reader, recall evidence, coverage,
  probe vectors, rollback, and optional thresholds; exit code 0
  means promote, 2 means hold, 3 means reject. The demo now
  includes the gate over synthetic index inputs, where it promotes
  (model and dimension change from 12 to 16 at a toy dimension,
  coverage 0.995, recall change 0.030 overall and 0.020 on the
  billing slice). Synthetic config example under `examples/`.
- New seeded eval, `eval/run_embedding_gate_eval.py`: 23 families,
  40 synthetic scenarios each, seed 42. A clean migration and a
  same model reindex promote 40/40 each. Reader model skew,
  writer dimension skew, normalization and metric skew, an
  in-place mutation, recall regression, slice collapse under a
  passing headline, probe norm violations, a zero probe vector,
  a probe dimension mismatch, evidence pinned to another version,
  and skew next to an incomplete backfill reject 40/40 each. A
  straddling recall interval, missing or undersized recall
  evidence, an incomplete backfill, a stale fraction above the
  cap, a missing writer declaration, a duplicate suite, and a
  missing rollback target hold 40/40 each. A recall suite over
  easy queries promotes 40/40, pinning the documented limit.
  Synthetic templates only; counts describe the decision rule,
  not real indexes.
- Test suite grows from 403 to 470 tests.

## 0.10.0 - 2026-12-30

SLO burn rate and error budget gate. The canary decision compares
a candidate against a baseline while a slice is serving, and the
inference budget gate prices a candidate before a swap. Neither
watches the service level objective once a deployment is live:
how fast is the error budget burning over the last hour and the
last day, and is that fast enough to act on now, or is it noise
in a small window?

- New `fde_toolkit.slo_burn` module. `evaluate_slo_burn` takes
  recent windows (window length in hours plus total, bad, and
  good event counts, any two of the three) and returns within
  budget, hold, or alert. Burn rate is the observed bad event
  rate divided by the rate the SLO allows, so 1 spends the budget
  exactly as fast as the SLO window permits. Each window is
  judged by a Wilson confidence interval on its bad event rate,
  scaled into burn units: the whole interval at or above the
  fast threshold (14.4 by default) is a fast burn alert, the
  whole interval at or above the slow threshold (3 by default)
  is a slow burn alert, the whole interval below the slow
  threshold is within budget, and a straddling interval holds
  for more events. A point estimate above the fast threshold can
  therefore still hold on a small window; the defaults are
  starting points in the shape of common multiwindow alerting
  practice, not standards.
- The gate fails closed to hold. No windows, a missing required
  window (`required_window_names`, so a missing short window
  cannot leave only a calm long one), duplicate window names,
  unknown fields, inconsistent counts, a non-positive window
  length, and a window below `min_events` all hold with explicit
  reasons. A confirmed burn still alerts when another window is
  broken, and the reasons list names every hold next to the
  alert.
- When the caller supplies `budget_remaining_fraction`, it is
  checked against a floor (zero by default, so an exhausted
  budget alerts even when the recent windows are calm), and each
  window reports the fraction of the whole budget it consumed
  and how many hours the remaining budget lasts if that window
  burn rate continues. The projection is arithmetic on the
  supplied numbers, not a forecast, and overlapping windows must
  not have their consumption summed; the module docs say both
  plainly. The gate does not fetch metrics, define bad events,
  or page anyone.
- CLI: `fde-toolkit slo-burn <config.json>` reading windows,
  optional thresholds, and an optional remaining budget fraction,
  exit code 0 means within budget, 2 means hold, 3 means alert.
  The demo now includes the gate over synthetic windows, where it
  is within budget (burn rates 0.4, 0.5, and 0.4 over 1, 6, and
  24 hour windows at a 99.9 percent SLO, 72 percent of the
  budget remaining). Synthetic config example under `examples/`.
- New seeded eval, `eval/run_slo_burn_eval.py`: 13 families, 40
  synthetic scenarios each, seed 42. Healthy windows stay within
  budget 40/40. Fast burn, slow burn, an exhausted budget, and a
  fast burn next to a broken window alert 40/40 each. An interval
  straddling the slow threshold, an undersized severe burn, a
  missing required window, a duplicate window, inconsistent
  counts, an unknown field, and an invalid remaining fraction
  hold 40/40 each. A wrong bad event definition that counts no
  failures stays within budget 40/40, pinning the documented
  limit. Synthetic templates only; counts describe the decision
  rule, not real services.
- Test suite grows from 352 to 403 tests.

## 0.9.0 - 2026-12-28

Prompt and config promotion gate. The prompt registry versions
prompts and compares eval runs, and the serving gates judge a
candidate on live signals. Neither answers the promotion time
question: may this exact prompt or config version replace the
incumbent in production, on what evidence, and what do we roll
back to if it misbehaves? That decision is often a quoted pass
rate from an eval run nobody can locate, measured on a version
that has since been edited, with no rollback target recorded
until something breaks.

- New `fde_toolkit.prompt_gate` module.
  `evaluate_prompt_promotion` takes candidate and incumbent
  identity, attached eval evidence, and a rollback target, and
  returns promote, hold, or reject. Identity requires a kind
  (`prompt` or `config`), a name, a version, and a full SHA-256
  content digest per side; the name and kind must agree, the
  candidate version must sort after the incumbent version, and a
  shared version or shared digest rejects, because that is the
  incumbent renamed, not a new version. `content_digest` hashes
  prompt text as UTF-8 and config mappings over canonical JSON,
  so key order does not change the digest.
- Promotion requires attached eval evidence: at least one suite,
  each with a suite name, a sample size per side, and a pass rate
  or score with an interval per side. Pass counts get a Wilson
  interval computed by the gate; a supplied interval must state
  its confidence level, contain its own score, and, for a pass
  rate, not claim precision far beyond what the sample size
  supports. Evidence is pinned to the candidate and incumbent
  versions, and to the candidate content digest when recorded, so
  evidence measured on an older edit rejects; unpinned evidence
  holds. When the candidate declares a model, the evidence must
  name the same model. Duplicate suite records hold, because two
  records for one suite is how a worse run gets dropped, and
  required suites missing from the evidence hold.
- Regression is a non-inferiority test per suite against a stated
  tolerance (`max_regression`, in the metric's own units): the
  whole interval for the candidate minus incumbent change inside
  the tolerance passes, entirely beyond it rejects, and straddling
  it holds for a larger eval set. Lower is better metrics such as
  error rate are judged in the other direction. Evidence is
  aggregate, so the change interval treats the sides as
  independent samples and is wider than a paired analysis; that
  errs toward holding, and the module docs say so.
- The rollback target is recorded before promotion, with name,
  version, and content digest. No target holds; a target that is
  the candidate, shares its digest, belongs to another name or
  kind, or sorts after the candidate rejects. Rolling back to
  the incumbent is reported as such, an older recorded target is
  allowed, and `require_rollback_is_incumbent` tightens that when
  the deployment wants it. Missing identity, missing or
  undersized evidence, and a straddling interval all hold with
  explicit reasons; a measured violation rejects even when other
  evidence is missing, and the reasons list names every hold next
  to the rejection.
- The decision records as an evidence bundle in the same style as
  the deployment gate bundle: inputs, effective thresholds, the
  report, a SHA-256 digest of each section over canonical JSON,
  and an optional HMAC signature. `verify_prompt_gate_bundle`
  re-checks every digest and recomputes the gate from the bundled
  inputs, so an edited verdict, pass count, or rollback target is
  detected; signature handling fails closed. A bundle of a held
  or rejected promotion is still valid evidence.
- CLI: `fde-toolkit prompt-gate <config.json>` reading candidate,
  incumbent, eval evidence, rollback, and optional thresholds,
  with `--bundle-out` and `--signing-key-env` as on the deployment
  gate; exit code 0 means promote, 2 means hold, 3 means reject.
  `fde-toolkit prompt-gate-verify <bundle.json>` verifies a
  bundle, exit code 2 means invalid. The demo now includes the
  gate over synthetic prompt inputs, where it promotes (support
  suite pass rate change 0.07 on 600 cases per side, safety suite
  change 0.03 on 1000 per side, error rate change -0.002, bundle
  verified valid). Synthetic config example under `examples/`.
- New seeded eval, `eval/run_prompt_gate_eval.py`: 21 families,
  40 synthetic scenarios each, seed 42. A clean prompt and a clean
  config promote 40/40 each. Regression beyond tolerance, error
  rate regression, evidence on an older version, evidence digest
  mismatch, rollback to the candidate, a shared digest with the
  incumbent, and a version that does not increase reject 40/40
  each. An interval straddling the tolerance, missing evidence,
  an undersized sample, a score with no interval, fabricated
  interval precision, a low confidence interval, duplicate suite
  evidence, a missing required suite, unpinned evidence, and a
  missing or digestless rollback target hold 40/40 each. A suite
  that measures the wrong thing promotes 40/40, pinning the
  documented limit. Synthetic templates only; counts describe the
  decision rule, not real prompts or configs.
- Test suite grows from 287 to 352 tests.

## 0.8.0 - 2026-12-27

Checkpoint promotion gate for fine-tuned checkpoints. The shadow
comparison, inference budget gate, and canary decision all judge a
candidate at serving time. A fine-tuned or post-trained checkpoint
needs a decision before that, and it fails in ways serving signals
cannot see: eval cases leaked into training inflate the score, a
headline gain hides a collapsing slice, and the artifact itself
may not be the one the comparison claims.

- New `fde_toolkit.checkpoint_gate` module.
  `evaluate_checkpoint_promotion` takes candidate lineage, baseline
  identity, paired per case eval scores, and the training and eval
  records, and returns promote, hold, or reject. Lineage requires
  checkpoint id, parent, training run, dataset, config, and
  tokenizer digests (SHA-256 hex), step, and the declared unique
  training record count. The parent must be the baseline
  checkpoint, the tokenizer must match the baseline tokenizer, the
  candidate must not be the baseline renamed or its own parent,
  and the training dataset digest must not equal the eval dataset
  digest.
- Contamination is checked four ways: shared record id (ids must
  be globally unique across splits), exact text after case,
  punctuation, and whitespace normalization, near duplicate text
  by word shingle containment over distinctive shingles (an eval
  case embedded in a longer training document counts; boilerplate
  shingles shared by more than 5 percent of training records are
  excluded so a shared template does not make every pair look
  alike), and shared group id, which catches a source document
  split across train and eval when no single record matches.
  Rates use all eval records as the denominator, so a violation
  found on partial text coverage rejects on a lower bound, while
  staying under the cap on partial coverage holds. Hash-only
  records hold unless the caller explicitly waives the near
  duplicate check. The near duplicate search runs through an
  inverted index with a candidate pair cap; exceeding the cap
  holds instead of passing an incomplete search. Examples report
  record ids and similarity, never record text.
- Eval regression is paired and per slice: the candidate minus
  baseline score change overall and per slice is a
  non-inferiority test against configurable margins, with an
  optional candidate mean score floor. The whole interval inside
  the margin passes, entirely beyond it rejects, and straddling
  it holds for a larger eval set. Slices below the slice minimum
  are reported with their change but only judged at or above it,
  unless named in `required_slices`, which is how retention
  slices are declared and where a missing slice holds.
- Manifest agreement and eval integrity fail closed to hold: the
  supplied training records must match the declared count, the
  scored cases must be the eval records checked for
  contamination, and duplicate case ids, duplicate eval texts,
  unmatched score ids, out of range scores, and every paired
  difference exactly zero on non-binary scores (the signature of
  an eval run that loaded the baseline twice) all hold. A
  measured violation rejects even when other evidence is missing,
  because a leaked eval case or a tokenizer mismatch is
  definitive on its own; the reasons list names every hold next
  to the rejection. Text comparison is lexical: paraphrased or
  translated contamination and base model pretraining
  contamination are not detected, and the module docs say so.
- CLI: `fde-toolkit checkpoint-gate <config.json>` reading
  candidate, baseline, scores (or baseline and candidate score
  lists), train and eval records, and optional thresholds; exit
  code 0 means promote, 2 means hold, 3 means reject. The demo
  now includes the gate over synthetic checkpoint inputs, where
  it promotes (mean score change 0.0163, candidate mean 0.8371
  against baseline 0.8208, every slice positive, no contaminated
  eval records on 240 synthetic cases). Synthetic config example
  under `examples/`.
- New seeded eval, `eval/run_checkpoint_gate_eval.py`: 18
  families, 40 synthetic scenarios each, seed 42. A clean
  checkpoint promotes 40/40. Overall regression, slice collapse
  under a positive headline, exact and embedded contamination,
  shared record id, group leakage, and tokenizer and parent
  mismatches reject 40/40 each. An interval straddling the
  margin, missing lineage, undersized eval, missing train
  records, duplicate case ids, baseline loaded twice, manifest
  mismatch, and a missing required slice hold 40/40 each.
  Paraphrased contamination promotes 40/40, pinning the
  documented lexical limit. Synthetic templates only; counts
  describe the decision rule, not real checkpoints.
- Test suite grows from 242 to 287 tests.

## 0.7.0 - 2026-12-27

Inference budget gate for model swaps. The shadow comparison asks
whether a candidate is close to the baseline on the same requests,
and the canary decision asks whether a serving slice drifted from
the baseline window. Neither asks the absolute question a budget
owner asks before a swap: what does one successful task cost on the
candidate, how slow is its tail, how many tokens does it burn, and
how much of its input is served from the KV cache?

- New `fde_toolkit.inference_budget` module.
  `evaluate_inference_budget` takes per task candidate records and
  checks six budgets: cost per successful task (failed attempts in
  the numerator, only successes in the denominator, so a candidate
  that is cheap because it fails does not look efficient), p95
  latency, mean total tokens, mean output tokens, a KV cache hit
  rate floor (cached input tokens over input tokens, token
  weighted), and a success rate floor. The summary also reports
  cost per 1000 successful tasks and every measured quantity
  whether or not a budget was set for it.
- Every budget is judged by confidence interval, not point
  estimate: the whole interval inside the budget passes, entirely
  beyond it fails, and straddling it holds for more records. The
  two ratio metrics use the delta method, so uncertainty in both
  numerator and denominator counts; p95 uses distribution free
  order statistics; success rate uses Wilson; token means use a
  normal approximation. Confidence level, minimum records, and a
  field coverage floor are configurable. No multiple comparison
  correction, and sequential peeking makes the stated confidence
  optimistic; the module docs say so.
- Budgets have no defaults. An absolute dollar or millisecond
  figure belongs to the deployment, so an unset budget is reported
  as not checked and a run with no budget set holds instead of
  passing vacuously. Cost comes from an explicit `cost_usd` or a
  price table (flat or per model, USD per 1M tokens); cached input
  tokens bill at `cached_input_per_1m` only when the table gives
  one, so no discount is ever invented. Unpriced records hold the
  cost check rather than reading as free.
- Record integrity fails closed to hold and outranks an over
  budget verdict: duplicate task ids, malformed records, cached
  tokens above input tokens, unknowable success, partial coverage
  of any checked field, no successful tasks behind the cost ratio,
  and undersized samples all hold with explicit reasons.
- CLI: `fde-toolkit inference-budget <config.json>` reading
  records, optional thresholds, and optional pricing; exit code 0
  means within budget, 2 means hold, 3 means over budget. The demo
  now includes the budget gate over synthetic candidate records,
  where it sits within budget (cost per successful task 0.00276
  USD, p95 latency 1856.5 ms, KV cache hit rate 0.700, success
  rate 0.9875 on 400 synthetic records). Synthetic config example
  under `examples/`.
- New seeded eval, `eval/run_inference_budget_eval.py`: 11
  families, 40 synthetic scenarios each, seed 42. A clean
  candidate sits within budget 40/40. Output token blowout,
  latency tail blowout, KV cache collapse, and cheap failures go
  over budget 40/40 each. A bimodal cost distribution whose mean
  sits on the budget holds 40/40, as do missing cache fields,
  unpriced records, duplicate task ids, no budgets configured,
  and undersized samples. Synthetic templates only; counts
  describe the decision rule, not real traffic.
- Test suite grows from 214 to 242 tests.

## 0.6.0 - 2026-12-27

Shadow mode comparison. The canary decision compares point estimates
from two windows because a serving slice needs a decision. Before a
candidate serves anyone, shadow mode mirrors live requests to it, and
nothing said how to judge those paired records, or how much shadow
traffic is enough to judge at all.

- New `fde_toolkit.shadow` module. `evaluate_shadow` takes pre-joined
  pairs or separate baseline and candidate record lists joined on
  `request_id`, and computes every guardrail from the paired
  differences, so traffic mix and request difficulty cancel out.
  Guardrails cover error rate, latency, cost, and a per request
  quality score. Error rate and quality margins are absolute
  fractions; latency and cost margins are relative to the baseline
  mean. Every guardrail reports baseline and candidate means, the
  paired delta, its confidence interval, the margin, the pair count,
  and a reason; the error guardrail also reports discordant pairs.
- Each guardrail is a non-inferiority test, not a point estimate
  comparison. The interval entirely inside the margin passes,
  entirely beyond it rejects, and straddling it holds for more
  shadow traffic. A point estimate inside the margin can therefore
  hold, and a point estimate beyond it can hold instead of
  rejecting; both are the sample saying it cannot tell yet, and
  shadow traffic is cheap. Confidence level, margins, minimum
  pairs, minimum match rate, and cost and quality coverage floors
  are configurable. Intervals are normal approximations with no
  multiple comparison correction, and sequential peeking makes the
  stated confidence optimistic; the module docs say so.
- Join integrity fails closed to hold and outranks a rejection:
  duplicate request ids, records without an id, malformed records,
  a match rate below the floor, missing fields, partial cost or
  quality coverage, a zero baseline mean behind a relative delta,
  and samples below the minimum all hold with explicit reasons. A
  candidate is not serving users, so no verdict is owed on a broken
  or biased join.
- CLI: `fde-toolkit shadow <config.json>` reading pairs, or baseline
  and candidate lists, plus optional thresholds; exit code 0 means
  advance, 2 means hold, 3 means reject. The demo now includes the
  shadow comparison over synthetic paired records, where it
  advances. Synthetic shadow config example under `examples/`.
- New seeded eval, `eval/run_shadow_eval.py`: 15 families, 40
  synthetic scenarios each, seed 42. Clean and identical candidates
  advance 40/40 each, as does a small quality drop. Severe error,
  latency, cost, and quality regressions reject 40/40 each. The two
  straddle families hold 40/40 each: an error point estimate inside
  the margin whose interval straddles it, and one beyond the margin
  whose interval straddles it. Noisy latency at the margin, missing
  quality, partial cost coverage, duplicate ids, low match rate,
  and undersized samples hold 40/40 each. Synthetic templates only;
  counts describe the decision rule, not real traffic.
- Test suite grows from 176 to 214 tests.

## 0.5.0 - 2026-12-26

Canary rollout decision. The deployment gate says whether a change
may go live; nothing said what to do once a canary slice is serving
and its numbers start coming in next to the baseline.

- New `fde_toolkit.canary` module. `evaluate_canary` compares
  baseline and canary signals in the shapes the toolkit already
  produces (a `summarize_traces` summary and an
  `evaluate_rag_dataset` report per side, flat aliases accepted)
  against guardrail deltas: error rate, p95 latency, mean cost per
  trace, faithfulness, and recall at k. Error rate, faithfulness,
  and recall deltas are absolute fractions; latency and cost deltas
  are relative to the baseline. Each guardrail has a hold threshold
  and a rollback threshold, and every guardrail is always reported
  with baseline, canary, delta, both thresholds, status, and a
  reason. Sample sizes are guardrails of their own, per side.
- The verdict fails closed to hold. A missing section, a missing or
  unusable field, an out of range rate, unpriced traces behind a
  cost mean, a zero baseline behind a relative delta, or a sample
  below the configured minimum all hold with an explicit reason
  instead of promoting. Rollback only comes from a guardrail breach
  measured on an adequate sample, so a severe error delta on a
  handful of canary traces holds rather than rolling back on noise.
  A severe breach on an adequate sample still rolls back even when
  another evidence family is missing. This is a heuristic over
  summary numbers, not a statistical test: no variance, traffic mix,
  or window comparability modelling, and the docs say so.
- CLI: `fde-toolkit canary <config.json>` reading baseline, canary,
  and optional thresholds sections; exit code 0 means promote, 2
  means hold, 3 means rollback, so CI can tell the verdicts apart.
  The demo now includes the canary decision over synthetic baseline
  and canary summaries, where it promotes. Synthetic canary config
  example under `examples/`.
- New seeded eval, `eval/run_canary_eval.py`: 12 families, 40
  synthetic scenarios each, seed 42. Clean canaries promote 40/40.
  Mild error, latency, and recall regressions hold 40/40 each.
  Severe error, latency, cost, and faithfulness regressions roll
  back 40/40 each. Undersized canaries hold 40/40, including a
  severe error delta on 20 traces, which holds 40/40 rather than
  rolling back on noise. Missing evidence holds 40/40, and missing
  RAG evidence next to a severe error regression still rolls back
  40/40. Synthetic templates only; counts describe the decision
  rule, not real traffic.
- Test suite grows from 141 to 176 tests.

## 0.4.0 - 2026-12-26

Gate evidence bundles. A gate verdict quoted in a handoff doc could
not be audited later: nothing recorded which signals and thresholds
produced it, or whether the quoted numbers were the ones the gate
saw.

- New `fde_toolkit.evidence` module. `build_evidence_bundle` packages
  the readiness, trace, and RAG inputs exactly as supplied, the
  effective thresholds with defaults filled in, the gate report
  computed from those inputs, caller metadata, and a SHA-256 digest
  of each section plus the whole bundle. Digests run over canonical
  JSON (sorted keys, tight separators, non-finite numbers and
  non-JSON values rejected), so reformatting or reordering keys does
  not change them. A bundle of a failing gate is valid evidence: it
  records the absence or weakness faithfully.
- `verify_evidence_bundle` reports every check instead of raising on
  malformed bundles: structure, timestamp, provenance, each section
  digest, the bundle digest, and gate recomputation. Recomputation
  compares the stored report with what the bundled inputs and
  thresholds actually produce, so editing a verdict, an observed
  value, an input metric, or a threshold is detected even if one
  section digest is recomputed to match.
- Optional HMAC-SHA256 signing over the bundle digest. Digests give
  integrity, not authenticity: a fully rebuilt unsigned bundle is
  self-consistent and verifies, which the docs and eval state plainly
  as the limit. Signing ties a bundle to a key holder. Verification
  fails closed for a signed bundle checked without a key, and for a
  key supplied against an unsigned bundle.
- CLI: `fde-toolkit evidence build <gate-config> --out bundle.json`
  with `--metadata key=value`, `--created-at`, and
  `--signing-key-env VAR`; `fde-toolkit evidence verify bundle.json`
  exits 2 on an invalid bundle. Keys are read from the environment,
  never from the command line. `gate --bundle-out` writes a bundle in
  the same run. The demo builds and verifies a bundle over its
  synthetic signals.
- New seeded eval, `eval/run_evidence_eval.py`: 16 families, 40
  synthetic scenarios each, seed 42. Legitimate unsigned, reformatted,
  and signed bundles verify 40/40 with no false alarms. Eleven tamper
  families (verdict flip, observed edit, input edit, threshold
  loosening, section deletion, metadata edit, digest replacement,
  backdating, signed input edit, wrong key, missing key) are each
  detected 40/40. A full rebuild against a signed bundle is detected
  40/40; a full rebuild of an unsigned bundle verifies 40/40, as
  documented. Synthetic templates only; rates describe the
  mechanism, not real deployments.
- Test suite grows from 107 to 141 tests.

## 0.3.0

- Deployment gate (`fde_toolkit.gate`): one go or no-go verdict
  combining the readiness result (score and blockers), the trace
  summary (error rate, p95 latency, cost completeness), and RAG eval
  metrics (recall at k, faithfulness, citation coverage) against
  caller-supplied thresholds with documented defaults. Every check
  reports name, observed value, threshold, pass or fail, and a
  reason. Missing or empty signal sections, missing fields, and
  samples below the configured minimum fail closed with an explicit
  reason instead of being skipped.
- `fde-toolkit gate <config.json>` CLI subcommand reading readiness,
  traces, rag, and optional thresholds sections; exit code 2 means
  no-go. The demo now includes the gate over its synthetic signals,
  where it fails on the planted blocker and weak faithfulness case.
- Synthetic gate config example under `examples/`.

## 0.2.0

- OpenTelemetry adapter (`fde_toolkit.otel`): OTLP JSON exports converted
  to trace records using GenAI semantic convention attributes, with
  error and exception mapping, non-GenAI span skipping, and malformed
  span reporting. Standard library only.

## 0.1.0

- Initial release: RAG eval, prompt registry, trace summarizer,
  readiness scorer, deployment templates, synthetic demo data.
