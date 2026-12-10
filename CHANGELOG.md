# Changelog

## Unreleased

### Features and behavior changes

- Added: `graphify-mesh-sync --lock-wait SECONDS` waits up to that long for
  another run's transaction lock instead of exiting 3 at once, so the hourly
  full sync can queue behind a Stop-hook per-repo run. It polls every 2 seconds
  against a monotonic deadline; still held after the wait exits 3. Default 0
  keeps the old fail-fast behavior.
- Changed: the graphifyy pin moves from 0.9.112 to 0.9.124. The sync records
  the graphify version per repo, so the next sync force-rebuilds every repo
  with `--producer-changed`. graphify 0.9.124 adds `.tpl` to its document
  suffixes; the mesh lists it in `DELIBERATELY_EXCLUDED_DOC` like `.j2`, so
  `.tpl` files stay out of the digest and no table change is needed.
- Changed: classification table v4 (`CLASSIFICATION_VERSION` 4) adds `.css`
  and `.liquid` to the code side, as graphify 0.9.123 does. Each repo's first
  v4 run is the one-walk migration: `update`, or `extract` when a document
  changed. `GRAPHIFY_MESH_CLASSIFICATION_VERSION=3` is a safe rollback only
  together with a graphify below 0.9.123: with 0.9.123 installed, graphify
  reads `.css` and `.liquid` but their edits no longer move the digest.
  `config_hash` now hashes the selected table's code suffixes, so the v1 to v3
  hashes change; the v4 hash does not depend on this.
- Added: `neighbors`, `subclasses` and `importers` `via` entries carry
  `lines` and `lines_file`: every line of the edge's own source file where
  graphify saw it (graphify's `edge_lines`, line 0 dropped), merged over
  parallel edges, and that file. Both are omitted when empty, or when the
  merged edges come from different files (reciprocal edges under
  `direction=both`).
- Added: MCP tool `import_cycles`: file-level circular imports in one
  registered repo, through graphify's `find_import_cycles`. Covers JS/TS
  imports and Python `from … import`; plain Python `import` and PHP `use` are
  `imports` edges and are not covered, so an empty result for those proves
  nothing. Results are cached per generation. Above 200 files in one import
  component only cycles of length <= 2 are searched (`cycle_search_limited`).
- Changed: the server imports `graphify.build.edge_lines` and
  `graphify.analyze.find_import_cycles` at module load, so it fails at
  startup on a graphify older than 0.9.123 instead of on the first call.
- Changed: the `naming: labeled ...` progress line also reports the chunk's
  LLM token usage (`<in> in / <out> out tokens, ~<n> in per batch`), taken
  from the backend's usage figures. Prompt text is never logged.
- Added: stage cache for the merge under `<global_dir>/cache/merge/` (one
  entry, about 93 MB). When no input graph.json, graphify install or child
  environment changed, a run reuses the last merged bytes instead of running
  `graphify merge-graphs`. Measured on a warm `--repo` run: merge 19.6 s to
  0.9 s. No key, and no reuse, unless GRAPHIFY_BIN's interpreter is the sync's
  own and graphify is a non-editable install. Published output is
  byte-identical. `GRAPHIFY_MESH_STAGE_CACHE=0` turns it off.
- Changed: published JSON artifacts and `output_hash` are encoded through the
  C JSON encoder in bounded chunks instead of the pure-Python streaming
  encoder, with byte-identical output. Measured offline on the fleet
  generation: global-graph.json 2.1 s to 0.5 s, `output_hash` 3.1 s to 0.8 s,
  lexical-index.json 1.6 s to 0.9 s. On a warm `--repo` run, validate_publish
  went from 20.7 s to 3.5 s, measured before dicts were split per key (about
  0.5 s more on the lexical index).
- Changed: `search` returns up to `k` hits, one per source file. Each file
  keeps the position and the score of its best node. The shown node is the
  file's best node other than the file node, for exact hits too.
  `collapse_files: false` restores per-node hits. `cross_project` and
  `context_pack` are unchanged.
- Fixed: the MMR same-file penalty compared paths without the repo, so a hit
  at the same path in a second repo was ranked down as a duplicate. This
  affects every ranked tool.
- Changed: symbol-anchor pins skip nodes whose source file is a test path
  (`tests/`, `*.stories.tsx`, ...) unless the query mentions tests, matching
  the test demotion already applied to fused results.
- Changed: the overlay API scan (`provides_api` / `consumes_api`) now skips
  every directory and file graphify itself skips (a dotfile named `.js` or
  `.php` is no longer read): `.graphifyignore`,
  `.gitignore`, the persisted `--exclude` list, graphify's skip-dir names and
  likely-secret paths, the same rules as the source digest. Edges whose files
  sit under such a path disappear from the overlay; published output differs
  from earlier versions on purpose. Each repo is walked once per run instead
  of twice.
- Added: stage cache for the API scan under `<global_dir>/cache/overlay_api/`,
  keyed on the repo's source digest and ignore-rule fingerprint. An unchanged
  repo skips the walk and every read. Off when `GRAPHIFY_MESH_CONTENT_DIGEST=0`.
  A scan is cached only when it matches the digest walk file for file, by
  content hash: never after a read or walk failure, a file edited between the
  two walks, or a digest with mtime markers. Each skip is logged at INFO and
  counted in `stage_cache.api.skipped`. Output is byte-identical with the cache
  on or off. Run report and `status.json` carry `stage_cache.api` hits and
  misses.
- Added: stage caches for the embedding, overlay and lexical stages under
  `<global_dir>/cache/`. An unchanged repo reuses its published shard without
  a re-hash. An unchanged repo pair reuses its exact-path overlay candidates,
  and an unchanged repo reuses its lexical partial. Published output is
  byte-identical with the cache on or off. Entries are written only after a
  successful publish, and entries the run did not use are collected.
  `GRAPHIFY_MESH_STAGE_CACHE=0` turns the caches off; no other value does.
- Added: `GRAPHIFY_MESH_EXACT_MAX_ROWS` (default `80000`) sets the row count
  up to which `similar_approach` compares every pair exactly. Above 90% of it
  the run logs a warning; above it the overlay uses LSH.
- Added: run report and `status.json` fields `overlay_rows`,
  `overlay_exact_max_rows` and `stage_cache` (per-stage hits and misses, and
  embedding shards reused).
- Changed: the embed, overlay and lexical stages share one read of each repo's
  `graph.json`. Its sha256 feeds both the embedding `inputs_digest` and the
  lexical cache key. The lexical stage reads each `manifest.json` once for both
  its key and its stale-semantic flags. Published shards from earlier runs miss
  the reuse check once and are re-hashed.
- Added: `graphify-mesh-sync --repo <id>`, repeatable, rebuilds only the
  selected repos and still publishes over all repos. Every other repo with a
  change keeps its last graph and state entry, shows status `deferred`, and is
  listed in the new `pending_repos` report field. An unselected repo whose
  accepted `graph.json` was rewritten or deleted shows `graph_drift_held` or
  `graph_missing_held` instead. It is not in `pending_repos`, and the run does
  not publish, whatever the stale ratio or `--allow-shrink`. An unknown or
  disabled id, or an unreadable or malformed registry, exits 2 before the
  lock; a held lock exits 3.
- Added: each `stage_rss` entry in the run report now carries `wall_s` and
  `cpu_s` for that stage. CPU time includes reaped `graphify` subprocesses.
- Changed: `graphifyy` is pinned to `==0.9.112` (was `>=0.9.95,<1.0`). The
  sync treats a new graphify version as a producer upgrade and force-rebuilds
  every repo with `--producer-changed`; with a range, a routine
  `pipx install --force` moved 0.9.104 to 0.9.112 and rebuilt all 25 repos.
  Raise the pin on purpose and expect one full forced run.
- Fixed: a change to a repo's ignore rules (`.graphifyignore`, an honoured
  `.gitignore`, the persisted `--exclude` list) now removes the nodes of files
  that became ignored. Incremental `graphify update` kept them: reproduced on
  0.9.103 and 0.9.105, where `--force` drops them. The digest walk fingerprints
  the rules, state records it as `ignore_rules_hash`, and a changed value runs
  `update --force` with `--producer-changed` for graphify-shrink-check. A repo
  with no recorded value is seeded, not rebuilt.
- Changed: `search` demotes Storybook stories (`*.stories.*`, `.storybook/`),
  fixtures (`DataFixtures/`, `fixtures/`), mocks (`__mocks__/`, `mocks/`), e2e
  dirs (`cypress/`, `e2e/`, `playwright/`) and `__snapshots__/` the same way it
  demotes tests, unless the query names them (`story`, `stories` and
  `storybook` join the opt-in words). Replay eval of 79 logged
  queries, k=5: top-1 38 to 39, top-3 55 to 55, absent 15 to 16 on the first
  opened file. "NavTabs centered alignment" now ranks `index.tsx` first; a
  typography query that wanted `index.stories.tsx` drops out of the top 5.
- Added: symbol-anchored ranking in `search`. A query token whose exact alias
  (`t` or `.t()`) names at most 10 nodes makes them anchor candidates, scored
  by the idf of the other query tokens in their own fields and depth-1
  EXTRACTED neighbours. A candidate scoring at least 10 and twice the next one
  is pinned after the exact hits with `match_type: "anchor"` (at most two).
  Measured on live data: `TeamsController.export()` for "team export role
  check HR company lead access" moves from #10 to the first anchor (45.47 vs
  10.13 for the runner-up). Without a dominant candidate the output is
  unchanged.
- Changed: the naming stage clusters and labels **in process** through
  graphify's Python API instead of shelling out to `graphify cluster-only` /
  `label`. Those commands rebuild the graph through `build_from_json`, which
  merges nodes sharing `(source_file, label)` without regard to `repo`; on the
  merged multi-repo graph that collapses nodes across repositories, and the
  resulting shrink trips upstream's own guard, so the stage exited 1 and killed
  the run. Measured on live data: 1 node lost, 29 edges rewired, 1537
  cross-repo colliding keys. The graph is now loaded with
  `networkx.node_link_graph`; only `community` and `community_name` are written
  onto it, and `assert_only_community_attrs_added` fails the run if anything
  else moved. Names are reused by community membership signature via
  `<global_dir>/naming/naming-state.json`, so an unchanged partition costs no
  backend call. An unreachable backend keeps every known name, gives the rest
  deterministic hub names marked provisional, and the next healthy run relabels
  exactly those. Community labeling is pinned to `max_concurrency=1` against
  upstream's default of 4: the backend serves one request at a time, so the
  fan-out bought 1.17x throughput for 3.4x per-call latency against the
  api-timeout budget. New settings: `GRAPHIFY_MESH_OLLAMA_API_TIMEOUT`
  (default 180 s). New direct dependencies `graphifyy[ollama]`, `openai` and
  `networkx`, because the stage imports them in **this** interpreter rather
  than in whatever `GRAPHIFY_BIN` resolves to, and a missing client degrades
  silently to placeholder names.
- Fixed: `graphify extract` no longer runs with `--force`, so the semantic
  cache is read again. That flag skips the cache READ while still writing it,
  so every run re-sent every semantic file to the model although the cache is
  keyed by content hash and prompt fingerprint and was correct all along. It
  was redundant anyway: this pipeline already picks `update`/`extract`/`noop`
  from its own source digest. Measured on a 13k-node repo with an unchanged
  tree: 527 s and 56 files re-sent with `--force`, 6 s and
  `semantic cache: 6 hit / 0 miss` without it, same graph. Replaying unchanged
  files from cache also stops the model omitting one of them at random — an
  omitted dispatched file makes graphify declare the extraction incomplete,
  which arms its shrink guard and refuses the write, and that had left six
  repositories permanently unrefreshed with the publish gate blocked.
- Fixed: `rewrite_repo_tags` now also remaps the nested `graph.hyperedges`
  slot, which upstream writes in parallel with the top-level key. On the live
  merged graph the top-level slot resolved 39/39 members and the nested one
  0/39, so every nested member reference dangled in the published generation.

- Added: optional per-call `cwd` argument on `search` and `context_pack`.
  `scope: "current"` resolves the CLIENT's directory, which is this argument
  when the caller sends one and the server process's cwd otherwise. The server
  documented "one process per client session"; run as one shared daemon for
  many sessions (a systemd user unit, cwd `$HOME`), `Path.cwd()` matched no
  registered repo root, so every implicit-scope call failed closed with
  "cannot resolve implicit scope". Resolution is unchanged otherwise: the
  directory is only matched against registered roots in `registry.json`, a
  relative or empty `cwd` is a tool error, and an unregistered one still fails
  closed rather than widening to a global search.
- Added: `graphify-mesh-server --transport http`, a shared streamable-HTTP
  daemon (stateless, `mcp` SDK, bearer token required via
  `GRAPHIFY_MESH_HTTP_TOKEN`, loopback bind with Host/Origin validation) so
  one process can serve every local agent instead of one process per client
  session. stdio stays the default and unchanged. With a shared daemon, `cwd`
  above stops being optional in practice: nothing injects the caller's
  directory automatically, so the caller passes it on every call. The tool
  descriptions for `search`/`context_pack` were reworded to say so, replacing
  the earlier "injected by the session proxy" wording.
- Changed: the server's own JSON-RPC transport (`server/protocol.py`) is
  removed; both stdio and HTTP now run through the `mcp` SDK's low-level
  `Server`, registered once from the same tool schemas/`call_tool` pair so
  the two transports cannot serve different tools. `mcp`, `starlette`, and
  `uvicorn` become required dependencies. `server/stdio_guard.py` keeps the
  line-size cap and the malformed-frame `-32700`/`-32600` responses the
  retired transport provided. An unrecognized JSON-RPC method answers
  `-32601`, matching the retired dispatcher.
- Changed: generation reads and reloads run under a writer-preferring
  read/write lock (`server/rwlock.py`) instead of being fused, so concurrent
  reads in the shared daemon no longer serialize behind each other while a
  reload is in flight. The registry cache (`server/scope.py`) and the
  per-generation similarity index cache (`server/similar.py`) are now
  individually lock-guarded against duplicate concurrent builds.
- Fixed: in HTTP mode one slow tool call blocked every other client. The
  synchronous `call_tool` ran inline in the async handler, so a `search`
  waiting on the embedding endpoint held the event loop for that whole
  timeout — other clients' calls, initialization and even the `401` for an
  unauthenticated request could not progress. Tool execution now runs off the
  loop under a bounded limiter (`sdk_app.TOOL_WORKER_LIMIT`, 8 threads).
- Fixed: a stale-capture race in `GenerationStore.ensure_fresh` could move the
  store onto an OLDER generation. The double check under the write lock
  compared the signature captured BEFORE the wait, so a thread that waited
  through a publish another thread had already loaded concluded a reload of
  its captured generation was due. The decision now comes from a fresh stat
  taken under the write lock; `_try_reload` still reads every artifact from
  the one realpath it is handed, so a publish landing mid-load cannot mix two
  generations.
- Fixed: a JSON object that is not a legal JSON-RPC 2.0 envelope
  (`{"jsonrpc":"2.0","id":7,"method":"tools/call","params":[]}`) got no
  correlated response. It reached the SDK's envelope validation, which raises
  instead of answering request 7, so the client waited for its own timeout.
  Both transports now check the envelope themselves
  (`server/frames.py:envelope_error`) and answer `-32602` for a params-shape
  error, `-32600` otherwise, preserving the request id. The existing `-32700`
  and `-32600` answers are unchanged.
- Fixed: HTTP parse and envelope errors returned the SDK's `str(JSONDecode
  Error)` / `str(ValidationError)`, which quote validation details and
  excerpts of the input, where stdio answers generically. The HTTP frame guard
  now answers the same generic coded error and logs the detail instead. The
  token gate stays outermost and unchanged: an unauthenticated request is
  still answered before a byte of its body is read.
- Changed: the incoming-message cap is one number for both transports
  (`server/frames.py:MAX_MESSAGE_BYTES`, 4 MiB), enforced on bytes actually
  received. HTTP previously took whatever default the installed SDK had, so
  the two transports stated different limits and the HTTP one moved with the
  SDK; stdio previously capped a line at 10 MB. The lower ceiling is
  deliberate: the shared daemon is one process serving every local agent, so
  its memory is a machine-wide resource, and no legitimate JSON-RPC frame for
  these five tools approaches 4 MiB.
- Added: the HTTP frame guard bounds concurrent body buffering with an
  `anyio.Semaphore` of `http_app.BODY_BUFFER_SLOTS` (8), held only while it
  reads a body and released the moment the body reaches the layer below, so
  its share of request bodies is capped at 8 x 4 MiB = 32 MiB. It queues
  rather than rejecting, and an idle keep-alive connection holds no slot.
  uvicorn's `limit_concurrency` is not used: it answers `503` on a count of
  open CONNECTIONS, which would reject a long-lived local client with nothing
  in flight. The guard also drops its parsed object and hands its buffer down
  without copying it, so it no longer keeps three representations of a body
  alive across the downstream call. Total inbound memory is still not a single
  number: the parsed-object cost is not a fixed multiple of the byte cap, and
  nothing here bounds how many requests sit below the guard at once.
- Changed: the `mcp` floor is `>=2.2,<3`, up from `>=1.12`, then `>=1.30`. The
  HTTP adapter passes `max_request_body_size`, which older releases do not
  accept, and an SDK that raises `TypeError` before the port opens is worse
  than a resolver conflict. `session_idle_timeout=None` was dropped instead of
  pinned: the SDK documents it as unused in stateless mode.
  `tests/server/test_sdk_surface.py` pins both facts. `starlette` moves to
  `>=1.6,<2`, closing five advisories present in 0.52.1 and unreachable under
  the old `<1` cap (PYSEC-2026-161, -248, -249, -2280, -2281); `uvicorn` moves
  to `>=0.53,<1`. In the lint extra, `mypy` moves to `>=2.3,<3`. Floors also
  rise for `pytest`, `pytest-cov`, `httpx`, `ruff`, `graphifyy`, `jsonschema`
  and `PyYAML`.
- Fixed: the `cwd` hook (`examples/hooks/graphify-mesh-cwd.py`) overwrote an
  explicitly supplied invalid `cwd` — `""`, whitespace or a number became the
  session directory, so a call that should have failed validation was answered
  for a different repository. It now fills `cwd` only when the key is absent,
  and still fails open on anything unexpected.

- Added: infra-outage classification for the extract backend. A health probe
  (GET `{base}/models`, the same endpoint the naming stage checks) now runs
  before each ollama-backed `extract`/`bootstrap` child is spawned — a
  per-launch re-probe, so both a start-of-run outage and mid-run recovery are
  caught — and again after a child fails. The probe is tri-state: a connect
  error, DNS failure, timeout, or 5xx is an **outage**; any **4xx** means the
  probe itself is misconfigured (bad key, wrong path, TLS/gateway) and fails
  **open** — logged once per run at ERROR naming the URL and status code,
  children spawn normally, real failures stay plain `failed`. Preflight-outage
  repos become `infra_skipped` without spawning the child; a failure with a
  down backend becomes `infra_failed` (`bootstrap_failed`/`shrink_refused` are
  never reclassified, and only genuine bootstrap failures are reported in
  `auto_add_failed`). Both statuses keep an existing last-good graph flowing
  to the merge (a first-time bootstrap has none and is omitted from the
  generation until the backend recovers) and are removed from the publish-gate
  ratios entirely — numerator **and** denominator, so in-grace repos never
  dilute the ratios for the repos that still count — for
  `GRAPHIFY_MESH_INFRA_GRACE_HOURS` (default `24`, finite and `>= 0`, measured
  from the outage start persisted as `infra_since`, cleared on the next
  successful refresh); past the grace they count toward the unrefreshed ratio.
  When an outage means not a single actionable repo was refreshed, the run is
  a noop: merge/naming/embedding/overlay/lexical-index/validate/publish are
  skipped with `publish_blocked_reason` "noop: infra outage — no repo
  refreshed, nothing to integrate" — unless a repo was removed (the removal
  must still be merged out and published) or any infra repo is past its grace
  window (a >grace total outage ends blocked on the unrefreshed threshold
  instead of looking like routine idling). When both publish gates trip in
  one run, `publish_blocked_reason` names both, joined with `"; "`.
  `status.json` now also reports `publish_blocking_repos`,
  `unrefreshed_repos`, `infra_repos_in_grace`, and `infra_repos_past_grace`.
  The probe URL falls back to `OLLAMA_BASE_URL` (the extract child's own
  endpoint env, deliberately not `GRAPHIFY_MESH_OLLAMA_BASE_URL`) only when
  `GRAPHIFY_MESH_EXTRACT_HEALTH_URL` is entirely unset — set-but-empty keeps
  the feature inert — with `_API_KEY`/`_TIMEOUT` companions; setting
  `GRAPHIFY_MESH_EXTRACT_HEALTH=off` (or an empty URL) disables the feature
  entirely, restoring the previous behavior where every failure stays
  `failed`. Motivation: a remote-Ollama blip marked 8/16 repos `failed` within
  seconds and blocked publish at 50% > 40% although the merged graph was
  complete — the healthy repos' work was discarded.
- Fixed: the manifest digest now keys on file **content** instead of
  `(size, mtime_ns)`. A `git checkout`, an editor save-without-edit, or a
  regenerated lockfile used to bump `semantic_hash` with byte-identical content,
  scheduling a full non-deterministic `graphify extract` whose output legitimately
  differs run to run. Measured cost is ~66 MB hashed per four repos — seconds
  against a multi-minute extract. `GRAPHIFY_MESH_CONTENT_DIGEST=0` restores the
  old mtime behaviour. An unreadable file degrades to the mtime marker for that
  entry instead of aborting the manifest.
- Fixed: a shrink refusal now advances *attempted* state (`refused_semantic_hash`
  + `refusal_streak`) while leaving accepted state and the last-good graph
  untouched. Previously a refusal recorded nothing, so `decide_action` saw a
  changed source forever and the repo re-extracted and was re-refused on every
  run — a permanent retry loop that also kept it in the stale bucket. After
  `REFUSAL_RETRY_LIMIT` refusals of the same digest, the repo holds its last-good
  graph until the source actually changes. The deterministic AST path stays
  available while the LLM path is suppressed.
- Changed: the publish gate no longer treats all stale statuses alike.
  `bootstrap_failed` (no graph) and `shrink_refused` (suspect graph) keep the
  `STALE_PUBLISH_THRESHOLD` (30%) gate; `failed` (refresh did not complete, e.g.
  an extract timeout, leaving valid last-good data) is gated separately at
  `UNREFRESHED_PUBLISH_THRESHOLD` (40%, env `GRAPHIFY_MESH_UNREFRESHED_THRESHOLD`).
  A couple of slow repos no longer veto a generation that is strictly newer for
  everyone else — an unpublished generation also freezes the embedding channel —
  while a systemic failure rate still blocks. `publish_blocking_repos` and
  `unrefreshed_repos` are reported separately so a refusal names its cause.
- Added: `GRAPHIFY_MESH_CLI_TIMEOUT` makes the per-subprocess timeout
  configurable (default unchanged at `900` s, clamped to `60`–`7200`). `extract`
  wall time scales with repo size and Ollama load, and a repo that needs longer
  failed with returncode `124` on every run without ever advancing state, so it
  counted toward the stale-ratio publish gate indefinitely.
- Changed: the per-repo shrink guard now tolerates a configurable fraction of
  loss instead of refusing any decrease. `extract` re-derives entities with an
  LLM and is non-deterministic, so an unchanged repo varies a few percent per
  run; because a refusal does not advance per-repo state, a strict guard made
  the repo re-extract and wobble again on every run, leaving it permanently
  stale and blocking publishes indefinitely. Counts below
  `old * (1 - GRAPHIFY_MESH_SHRINK_TOLERANCE)` (rounded up, default `0.10`) are
  still refused, so material loss is caught, and graphs small enough that the
  floor equals the old count keep exact-match semantics. Set the env var to `0`
  for the previous absolute behavior.
- Changed: `--allow-shrink` now also authorizes the per-repo shrink guard —
  an operator-authorized run accepts a legitimately smaller per-repo graph
  (status `updated`, state advanced) instead of refusing it on every sync
  run; without the flag, per-repo shrink refusal is unchanged.
- Added: filesystem discovery supports multiple ordered scan roots and a
  configurable project-directory nesting depth (default `4`, clamped to
  `1`–`8`). `--scan-root` is repeatable, `--scan-depth` sets the depth,
  `GRAPHIFY_MESH_SCAN_ROOTS` accepts a normalized colon-separated root list,
  `GRAPHIFY_MESH_APPROVED_ROOTS` configures trusted discovery roots, and
  `GRAPHIFY_MESH_SCAN_DEPTH` configures the depth. The legacy single-path
  `GRAPHIFY_MESH_SCAN_ROOT` remains a fallback; with no configured root,
  discovery still defaults to the current working directory.
- Breaking: `Settings.scan_root` and `Settings.approved_root` were renamed to
  `Settings.scan_roots` and `Settings.approved_roots` and now hold
  `list[Path]`; there is no backward-compatibility shim. `Settings` also gains
  `scan_depth`. `discover_filesystem` now takes plural `scan_roots` and
  `approved_roots` arguments plus `depth`, so direct callers must update.
- Changed: discovery now prunes hidden directories and directories named in
  `IGNORED_DIR_NAMES`, so projects at or below names such as `vendor`,
  `build`, `dist`, `node_modules`, and `.git` are no longer discoverable.
  Directory symlinks are no longer followed during the discovery walk, so a
  symlinked project directory is not discovered; this is security hardening.
  Deeper scans may surface new `unregistered_discovered` or duplicate report
  rows for reconciliation; these rows are report-only and are not errors.
- Fixed: an infra-outage grace window no longer expires while the host is
  suspended. This VM is saved host-side, so the guest never enters S3 and both
  CLOCK_MONOTONIC and CLOCK_BOOTTIME stop while CLOCK_REALTIME jumps on resume;
  a repo marked `infra_failed` could therefore cross its 24h grace with no
  retry ever having run, and then count toward the publish gate. Each run now
  stores a `{wall, mono, boot_id}` baseline under the reserved `__clock__` key
  in the state file and adds any growth in `realtime - monotonic` (at least 60s,
  same boot id) to every stored `infra_since` once. A dry run does not move the
  baseline, since it never writes state.
- Fixed: the stale-staging sweep no longer deletes a live dry run's staging
  directory. The sweep aged siblings by wall clock alone, and a resume-time
  jump can push a live (frozen) dry run's directory past the 6h threshold in
  one step. The sweep now probes `dry-run.lock` with a non-blocking `flock`
  and keeps any directory whose lock is held. The 6h threshold is unchanged.
- Changed: the `allow_shrink_once` token is now the attempt id, a 16-char
  sha256 prefix over the code and semantic source digests, instead of the bare
  `semantic_hash`. A code-only change keeps `semantic_hash`, so one approved
  token also accepted a different, unreviewed code shrink, and two different
  code-only refusals printed the same token. Tokens copied from a refusal
  before this change no longer match: the guard stays armed, and the next
  refusal prints a fresh token to copy. The refusal-retry hold is still keyed
  on `semantic_hash`.
- Fixed: a spent `allow_shrink_once` is written to the state file as soon as
  the shrink is accepted. The smaller `graph.json` was already on disk, but the
  spend lived only in memory until the end of the run, so a later stage that
  raised left the token unspent and able to authorize a second shrink. Only
  that repo's accepted entry is written onto the state read at run start; the
  rest of the state is still saved at the end as before. A dry run writes
  nothing.

## 0.0.6

### Performance

- Changed: the naming stage relabels only communities whose membership
  fingerprint changed, instead of re-labeling every community each run;
  per-project extraction runs in a bounded parallel pool — together roughly
  3x lower sync wall time.
- Changed: lexical index schema v3 and embedding vectors stored as `.npy`
  shards (memory-mappable by the server) to cut sync peak RSS.
- Changed: all large published artifacts (`global-graph.json`,
  `cross-project-overlay.json`, `lexical-index.json`) are written via streamed
  `JSONEncoder.iterencode` with compact separators instead of a whole-artifact
  `json.dumps` string — no full-artifact string in RAM and smaller files on
  disk; only `generation-manifest.json` keeps pretty-printing. `output_hash`
  streams the same encoding into the hasher (digest byte-identical to the
  previous implementation).
- Added: shared bounded source-line cache (`sync/source_cache.py`), keyed on
  path + mtime + size, used by every snippet builder — each source file is
  read at most once per pipeline run instead of once per node per stage.
- Changed: source-tree scans (`compute_source_manifest`, overlay API
  extraction) use a single pruned `os.walk` per repo instead of `rglob`
  passes that materialized ignored trees (`node_modules`, `.git`, vendor);
  manifest digests are byte-identical for unchanged trees. Overlay API
  extraction also shares file text between provider/consumer passes and
  finds enclosing classes via a precomputed position list + bisect instead
  of rescanning the file prefix per route.
- Changed: per-repo `graph.json` files are read and hashed once
  (hash + parse + node/edge counts from one buffer); publish reuses hashes
  computed during the per-project stage instead of re-reading every graph.
- Changed: server vector search takes per-repo `np.argpartition` shortlists
  instead of a full Python sort over every embedded node per query; MMR
  selection tracks running max-similarity incrementally (output verified
  identical); `find_similar` and its exact-label fallback use lazy
  per-generation indexes instead of full overlay/node scans per call;
  `context_pack` builds evidence cards lazily inside the token-budget loop
  (no snippet I/O past the cutoff); registry entries are cached keyed on
  mtime + size + inode.

### Memory

- Changed: `VectorShards.normalized()` no longer materializes a float32 copy
  of every mmap'd shard — the matrix stays memory-mapped and only per-row
  norms are cached (the copy previously multiplied across one server process
  per client session).
- Changed: the pipeline drops the pre-naming merged graph and the per-repo
  graph map as soon as their last consumers finish, instead of holding
  multiple whole-graph copies through embed/overlay/lexical; degraded naming
  restore mutates the graph in place instead of copying every node while the
  previous generation is also resident.

### Reliability and correctness

- Added: `generation-manifest.json` now records `artifact_sha256` (sha256 of
  each artifact's raw bytes, hashed as written) and `sync_started_at`. The
  server verifies artifacts by hashing raw bytes in one pass — an artifact
  present on disk without a hash entry is a consistency error — and falls
  back to the legacy canonical hash only for older generations. The manifest
  is written last, so an interrupted publish is always detectably incomplete.
- Fixed: the server read artifacts through the live `current` symlink, so a
  publish flipping mid-load could mix files from two generations; all
  artifacts are now read from the pinned resolved path with generation-id
  cross-checks for the overlay and embeddings (mismatched embeddings drop
  the vector channel with a degraded marker instead of serving wrong data).
- Fixed: store-level degraded markers (e.g. serving the previous generation
  after a rejected reload) were never surfaced; every tool response's
  `degraded` list now includes them.
- Fixed: JSON-RPC protocol gaps — unparseable input now gets `-32700`,
  non-object/batch messages `-32600`, mistyped `params`/tool arguments
  `-32602`/typed tool errors instead of generic internal errors, and
  notifications (including id-less known methods) never receive a response.
- Fixed: embedding batch failures retry once with backoff before degrading,
  and the fallback reuses the already-loaded previous shard; `--dry-run` no
  longer performs live embedding calls.
- Fixed: `prune_old_generations` completeness is manifest-aware — it removes
  generations that a crash left without declared artifacts, but no longer
  deletes legacy-shaped generations (graph + manifest only) that are valid
  rollback targets.
- Fixed: context-pack snippets are read from the live working tree; cards
  now carry `snippet_source`/`snippet_stale` provenance (staleness measured
  against `sync_started_at`) instead of presenting possibly-shifted lines as
  generation data.
- Fixed: validation error lists are capped (50 + summary line) so a broken
  merge cannot write millions of strings into `status.json`; a dead
  positional-identity branch in validation and a dead conditional in the
  state-advancement path were removed.

### Tooling and tests

- Added: tests for the transaction lock (cross-process contention, release on
  exception, CLI exit code 3), crash-mid-publish atomicity (before and inside
  the symlink flip), and the JSON-RPC error contract.
- Changed: CI uses pip caching, cancels superseded runs, measures coverage,
  and enforces `ruff format`; the release workflow no longer installs the
  upstream dependency from an unpinned git HEAD and no longer force-pushes
  over `gh-pages` history.
- Added: `dev` extra (`test` + `lint`); shared test fixtures consolidated
  under `tests/fixtures/`.

## 0.0.5

- Changed: package version is derived from git tags via `hatch-vcs` instead
  of a hand-maintained `__version__`.
- Added: release-time guard that rejects a release whose tag and resolved
  package version disagree.
- Changed: GitHub Actions steps bumped to current action versions.

## 0.0.4

- Fixed: `__version__` reported 0.0.2 regardless of the installed release.
- Fixed: unbounded disk growth — structural generation directories
  (`global-graph.json` + overlay + lexical-index, 200-500MB each) were never
  garbage-collected, accumulating one per sync run. Added
  `publish.prune_old_generations` (keeps last 2, matching the embeddings GC
  convention); it also removes generations left dangling by an interrupted
  publish.
- Fixed: excessive peak memory in `build_lexical_index` — postings were
  stored as `{"repo","key","field","weight"}` dicts (weight derivable from a
  3-entry constant) with the raw accumulation structure and the materialized
  output held simultaneously. Switched to compact `[repo, key, field]`
  arrays, dedup-during-accumulation, and pop-as-converted — ~43% lower peak
  memory and ~18-19% smaller on-disk index on fixture benchmarks.
  Lexical-index schema bumped to v2; the MCP server rejects a v1-shaped
  index instead of silently misreading it.
- Hardened: `_write_json_atomic` now fsyncs file data before the rename, so
  an interrupted write can't leave a durable-rename but garbage-content file
  behind an already-flipped `current`.

## 0.0.2

- Fixed: `--skip-labeling` never actually gated the naming stage — it only
  affected a log message and a validation bypass, so `graphify cluster-only`/
  `label` ran regardless of the flag. The skip path now bypasses the naming
  call entirely, guaranteeing zero network calls when passed.
- Fixed: a mid-run network failure (e.g. a DNS blip) during `graphify label`
  or an `/api/embed` batch call raised an uncaught exception and crashed the
  whole pipeline, discarding already-completed work. Both stages now degrade
  gracefully instead:
  - `naming.py`: falls back to `LABELING_DEGRADED`, keeping names already on
    disk rather than crashing.
  - `embedding.py`: new `EMBED_PARTIAL` status — repos already embedded this
    run keep their real vectors; the failed repo and any not-yet-reached
    repos fall back to their previous published shard.
- Fixed: `graphify cluster-only`/`label` can hit their own internal
  shrink-guard (e.g. after a malformed node causes a node-count mismatch),
  print "Done" and exit 0, yet silently write zero `community_name` values.
  `run_naming` now verifies real names actually landed before reporting
  `LABELING_OK`, degrading instead of returning a false success.
- Added: per-repo and per-batch progress logging for the sync/naming/
  embedding stages (previously silent for the full run duration).
- Added: regression tests for the three fixes above.

## 0.0.1

Initial extraction from knowledge-base's in-repo sync engine into a
standalone installable package.
