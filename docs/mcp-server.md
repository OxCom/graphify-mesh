# MCP server

`graphify-mesh-server` is one console script with two transports, both
registered once against the `mcp` SDK's low-level `Server`
(`server/sdk_app.py`) from the same `tool_schemas()` / `call_tool()` pair, so
the 5-tool surface cannot drift between modes. Both the `list_tools` and
`call_tool` handlers catch any unexpected exception, log the traceback to
stderr, and return a generic error with no exception text to the client.

- **stdio** (default, no flags): one process per client session, unchanged
  behavior. Exits cleanly the moment the client closes stdin.
- **`--transport http`**: one shared daemon serving every local agent over
  streamable HTTP, reachable by URL instead of a spawned process per session.

The advertised server name is **`graphify-mesh`**.

## Transport selection

| Flag | Env | Default | Meaning |
|------|-----|---------|---------|
| `--transport {stdio,http}` | `GRAPHIFY_MESH_TRANSPORT` | `stdio` | Which transport to run. |
| `--host HOST` | `GRAPHIFY_MESH_HTTP_HOST` | `127.0.0.1` | HTTP bind address. |
| `--port PORT` | `GRAPHIFY_MESH_HTTP_PORT` | `19744` | HTTP bind port. |
| `--path PATH` | `GRAPHIFY_MESH_HTTP_PATH` | `/mcp` | HTTP mount path. |
| `--allow-public-bind` | `GRAPHIFY_MESH_ALLOW_PUBLIC_BIND` | off | Required to bind any non-loopback host, wildcards and concrete interface addresses alike. See `configuration.md` for what counts as loopback. |
| — | `GRAPHIFY_MESH_HTTP_TOKEN` | none | Bearer token; required when `transport=http`, minimum 32 characters. |

The server also reads the query-embedding variables
(`GRAPHIFY_MESH_OLLAMA_EMBED_BASE_URL`, `GRAPHIFY_MESH_OLLAMA_EMBED_MODEL`,
`GRAPHIFY_MESH_EMBED_NUM_CTX`, `GRAPHIFY_MESH_QUERY_EMBED_TIMEOUT`,
`GRAPHIFY_MESH_QUERY_EMBED_COOLDOWN`);
see [`configuration.md`](configuration.md).

A flag beats its environment variable, which beats the default. stdio mode
ignores the HTTP variables and the token entirely.

## Protocol

**stdio**: newline-delimited JSON-RPC 2.0 objects on stdin/stdout. Methods:
`initialize`, `tools/list`, `tools/call`. The client starts the process,
exchanges messages, then closes stdin; the server exits with code 0.

`server/stdio_guard.py` restores three protections the SDK's own stdin reader
does not provide: a line over 4 MiB (`server/frames.py:MAX_MESSAGE_BYTES`) is
drained in bounded chunks rather than buffered whole; a line that is not
parseable JSON, or not a single JSON object (including a batch array), is
answered with the exact JSON-RPC `-32700` or `-32600` before it reaches the
SDK; and a JSON object that is not a legal JSON-RPC 2.0 envelope is answered
`-32602` for a params-shape error and `-32600` otherwise, correlated with the
request id when the frame carries a legal one. Without that third check such
a frame reached the SDK's pydantic validation, which raises instead of
answering the request, leaving the client to wait for its own timeout. An
unrecognized JSON-RPC method answers `-32601`.

Minimal handshake:

```json
{"jsonrpc": "2.0", "id": 1, "method": "initialize"}
{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
{"jsonrpc": "2.0", "id": 3, "method": "tools/call",
 "params": {"name": "search", "arguments": {"q": "auth guard", "scope": "current"}}}
```

**HTTP**: streamable HTTP at `http://<host>:<port><path>` (default
`http://127.0.0.1:19744/mcp`), stateless (`json_response=True`,
`stateless=True`, no sessions, no SSE, no `Mcp-Session-Id`). Every request
needs `Authorization: Bearer <token>`; a missing or wrong token gets `401`
with body exactly `{"error": "unauthorized"}`. The token is never logged.
`Host`/`Origin` are validated against the bind address and the localhost
aliases (MCP's DNS-rebinding protection) when the bind is a loopback one; a
non-loopback bind accepts any `Host`, since it is reachable under many names
and the bearer token is the real gate. Both the bind permission and this
branch decide on the same `is_loopback_bind` rule, so they cannot disagree.

Past the token gate, `http_app.py`'s frame guard applies the same two rules
stdio applies, so a client sees one protocol whichever transport it speaks: a
request body is capped at `MAX_MESSAGE_BYTES` counted on bytes actually
received (a chunked client has no `Content-Length` to trust), answered `413`
with `{"error": "request body too large"}` and the rest of the body never
read; and a malformed frame gets the generic `-32700`/`-32600`/`-32602` error
with HTTP `400`, with the parse or validation detail logged instead of
returned. The SDK's own errors quote the offending input, which is what the
guard replaces. The same cap is passed to the session manager as
`max_request_body_size`, so both layers state one number.

### Inbound memory

A body being read is held whole in this one shared process, so the guard
bounds how many it reads at once: an `anyio.Semaphore` of
`http_app.BODY_BUFFER_SLOTS` (8), taken before the first byte and handed back
the moment the body reaches the layer below. That caps the guard's own share
of request bodies at 8 x 4 MiB = **32 MiB**.

Reaching the bound queues, it never rejects. A request waits for a slot,
typically for microseconds, and an operator sees latency on a burst rather
than an error; a client sitting on an idle keep-alive connection holds no slot
and is unaffected. uvicorn's `limit_concurrency` is deliberately NOT used: it
answers HTTP `503` once the number of open **connections** reaches the limit,
which on a daemon whose whole purpose is many long-lived local clients would
reject a client with nothing in flight.

Below the guard the session manager keeps its own buffer and copy of each body
it is handed, and both layers parse the JSON. The parsed Python objects are
the larger cost and are not a fixed multiple of the byte cap: a 4 MiB
document of many small values expands several times over as Python objects,
while a 4 MiB single string barely expands. The guard drops its own parsed
object and its buffer before dispatching downstream, so the copies below it
are the ones that live for the call. Nothing in this package bounds how many
requests are in that state at once, so total inbound memory is not a single
number — `BODY_BUFFER_SLOTS` x 4 MiB is the bound on the guard's share, not on
the daemon's.

If no consistent generation has been published yet, tool calls fail closed
(an error result) on either transport, rather than serving a partial or stale
graph. The one exception is `list_repos`, which still serves the registry part.

## Concurrency (HTTP mode)

Reads run in parallel. A generation reload loads and indexes the new
generation without holding the read/write lock (`server/rwlock.py`); only the
final swap takes the exclusive write lock. One thread loads at a time
(`GenerationStore._reload_mutex`); while a generation is already served, other
calls keep getting it during the load instead of waiting. Only the first load
of a process blocks callers. Each finished reload logs
`reload of <generation> finished in N s` at INFO. The two read-path caches — the registry
cache in `server/scope.py` and the per-generation index cache in
`server/similar.py` — are each guarded by their own lock, with the fast hit
path lock-free.

## The 12 tools

The `initialize` result carries an `instructions` string
(`server/server.py:SERVER_INSTRUCTIONS`) that names which question goes to which
tool. A client that defers this server's tool schemas still keeps that text in
the model's context, and the purpose-named tools below make the tool name alone
say what it answers.

### `list_repos`
Lists the registered, enabled repositories with their roots, and the repo a directory belongs to. Start here to find valid `repo_id`s for `scope="repo:<id>"`, `repos`/`exclude_repos`, `project_map` and `neighbors`.

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `cwd` | string | process directory (stdio), none (HTTP) | Absolute path of a directory; `current` in the result is the registered repo containing it. |

| Result field | Notes |
|--------------|-------|
| `repos[].repo_id` | Enabled repos only, sorted by id. |
| `repos[].root` | Absolute path on the server's filesystem. |
| `repos[].in_generation` | Whether the served generation contains the repo. `null` with no generation. |
| `repos[].node_count` | Nodes of the repo in the served generation. `null` with no generation. |
| `repos[].stale` | See below. `null` with no generation. |
| `current` | `repo_id` containing `cwd`, or `null`. |
| `generation` | `{id, created_at}` of the served generation, or `null`. |
| `degraded` | Reduced-quality modes, see below. |

- `root` is an absolute path on the server's filesystem. The HTTP daemon returns it to any client that holds the bearer token.
- It is the one tool that answers without a published generation: the graph fields are `null` and `degraded` carries `no_generation_published`.
- `stale` means the last sync of that repo failed or was refused and its last-good graph was carried forward. It does not mean the repo is behind HEAD.
- `degraded` carries `registry_changed_since_generation` when `registry.json` was edited after the served generation was published.
- Without `cwd`, stdio uses the process directory. HTTP returns `current: null`.

### `search`
Hybrid lexical + vector + structural search within a **scope**. Scope defaults
to the current project and only widens when asked. Fails closed if
`scope="current"` cannot be resolved against `registry.json`.

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `q` | string | — (required) | Query text. |
| `scope` | string | `current` | `current`, `all`, or `repo:<id>`. `all` means every **enabled** repo in `registry.json`, not "no filter": a repo disabled since the generation was published is not served. With no enabled repo at all, `all` raises rather than searching everything. |
| `k` | integer | ranking default | Max results. |
| `collapse_files` | boolean | `true` | One hit per source file (see "Per-file collapse" below). `false` returns every matching node, several per file. A non-boolean is an error. |
| `cwd` | string | — | "Absolute path of the project directory this call is about, used to resolve scope='current'. Pass it on every call — one session can move between projects. Omit it only with an explicit scope ('all' or 'repo:<id>'); a directory outside registry.json is refused." |

Each `search` hit carries a `match_type`: `exact` when the whole query is an
exact alias of the node (FQCN, label, bare method name, and the file basename on
the file node only; a YAML/JSON key node's label alias is its dotted key path), then
`anchor`, then `fused` for the ranked hybrid results. A query token whose alias
(`t` or `.t()`) names 1 to 10 nodes makes those nodes anchor candidates, each
scored by the idf of the other query tokens found in its own fields and in its
depth-1 EXTRACTED neighbours. A neighbour in the candidate's own file (same
repo and path) counts for a token only when the candidate matches that token
itself: it can confirm a query word, never supply one
(`server/anchors.py:_candidate_scores`). At most two candidates are pinned, each only if it
scores at least 10 and at least twice the next candidate; otherwise no `anchor`
hit appears and ranking is unchanged. The idf is corpus-wide, not per scope.
`cross_project` and `context_pack` rank through the same code, so anchors apply
to them as well.

A hit with `stale: true` is an LLM-written (`_origin: semantic`) node on a file
that graphify changed after the LLM pass: `update` keeps such nodes and `extract`
never re-reads YAML, so they no longer match the file. The sync derives the flag
from graphify's `manifest.json` (non-empty `ast_hash`, `semantic_hash == ""`) and
lists the document ids under `stale_semantic` in `lexical-index.json` (additive,
schema version unchanged). Ranking multiplies a stale node's fused score by
`STALE_SEMANTIC_PENALTY` (`server/ranking.py`, 0.5; 1.0 disables). Stale nodes are
demoted, never dropped, and an exact-alias hit is flagged but not demoted.

Test and other non-source code is ranked below source unless the query asks for it
(`TEST_QUERY_PATTERN`: it contains `test`, `spec`/`specs`, `fixture`, `phpunit`,
`jest`, `cypress`, `e2e`, `mock`, `story`/`stories` or `storybook`,
case-insensitive). Such a node is one under a `test`, `tests`,
`__tests__`, `spec`, `specs`, `testing`, `DataFixtures`, `fixtures`, `__mocks__`,
`mocks`, `cypress`, `e2e`, `playwright`, `__snapshots__` or `.storybook`
directory, or a file named like a test or a story (`*Test.php`, `test_*.py`,
`*_test.py`, `*_test.go`, `*.test.ts`, `*.spec.tsx`, `*.stories.tsx`, ...;
`server/ranking.py:is_test_path`). The lexical
and vector retrievers split source from test before the depth cut: each keeps
its best source nodes up to its depth from its whole score order, then its best
`TEST_CANDIDATE_DEPTH` (10) test nodes behind them (`server/retrieval.py`).
Each candidate list then puts test nodes after source nodes before fusion, and
the fused score of a test node is multiplied by `TEST_PATH_PENALTY_FACTOR`
(0.3; 1.0 disables the score penalty). One fused result slot in every
`TEST_RESULT_SLOT_EVERY` (10) is kept for the best remaining test hit, so with
10 or more fused slots a test stays reachable at the tail. Exact and anchor
hits are not demoted.

Fused ranking (`server/retrieval.py:rank`):

- **Lexical.** A key's score is field boost x idf, summed per query word. Each
  query word scores once per (key, field), so a key whose label several graph
  nodes share is not counted twice (`server/retrieval.py:lexical_candidates`).
- **Vector.** For a model whose name (last path segment) starts with
  `qwen3-embedding`, the query is sent as
  `Instruct: <task>\nQuery:<query>`; documents stay bare
  (`server/embed_query.py:instruct_query`).
- **Structural.** Seeded from the top 10 of the exact hits, then the lexical
  and vector lists fused, so a node only the vector side found still brings
  its neighbours.
- **Fusion.** Unweighted reciprocal rank fusion (`RRF_K` 60) over the three
  lists.
- **Diversification.** MMR (`MMR_LAMBDA` 0.7). Its similarity penalty applies
  between nodes of one file, the same path in the same repo. It is
  multiplied by the score spread between the best and the
  `MMR_SCALE_DEPTH`-th (10) best candidate, so penalty and relevance share one
  scale; all-tied scores keep the unscaled penalty
  (`server/ranking.py:mmr_penalty_scale`).
- **Per-file collapse.** `search` returns up to `k` hits, one per (repo,
  source file), unless `collapse_files` is `false`. An exact hit, then an
  anchor hit, keeps its file; several exact hits in one file use the same
  node preference as fused hits, then key order. Otherwise MMR orders the
  whole fused pool, and each file takes the position of its best-ranked node.
  The node shown is the file's best node other than the file node, the one
  cited at line 1 and labelled with the file name or a longer path suffix of
  it. The file node shows only when it is the file's only candidate
  (`server/retrieval.py:_representative_tier`). A fused hit's `score` is its
  file's best score, not the shown node's own, so scores fall down the list.
  A node the generation cannot resolve is skipped: the file's next node, or
  the next file, takes its place. The list holds fewer than `k` hits when the
  pool has fewer files. The reserved test slots are placed after the
  collapse, so a slot never repeats a shown file. `cross_project` and
  `context_pack` keep per-node results.

Hits from `search`, `cross_project` and `find_similar`, and `context_pack`
cards, carry no `community_name`: the labels proved unreliable and cost payload
without adding evidence.

### `cross_project`
Explicit cross-repo hybrid search, optionally restricted to a list of repos.

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `q` | string | — (required) | Query text. |
| `repos` | string[] | all enabled repos | Restrict to these `repo_id`s. Omitted means every enabled repo, never an unfiltered search; an unknown or disabled id is a hard error, and a registry with no enabled repo at all is an error too rather than an empty result. |
| `exclude_repos` | string[] | none | Drop these `repo_id`s from the search, after `repos` is applied (`repos` minus `exclude_repos`). Same shape rules as `repos`; an unknown or disabled id is a hard error, and an empty remainder is an error ("exclude_repos leaves no repo to search"). |
| `k` | integer | ranking default | Max results. |

`cross_project` always returns per-node hits and ignores a `collapse_files` argument.

`degraded` in the result lists reduced-quality modes. `embeddings_unavailable:*`
means lexical-only ranking: scores are low and order is weak, so treat the hits
as candidates to open, not a ranked answer.

### `find_similar`
Structurally / semantically similar nodes to a given node or label; can be
restricted to cross-repo matches only.

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `node` | string | — (required) | Node id or label. |
| `k` | integer | ranking default | Max results. |
| `cross_repo_only` | boolean | `false` | Exclude same-repo matches. |

### `project_map`
Structural overview of one **registered** repo in the current generation: node
count, community breakdown, top hub nodes. Takes a `repo_id` that must resolve
against `registry.json` — never an arbitrary on-disk path.

`community_breakdown` keeps only communities of 2 or more nodes, and at most
the 25 largest (`COMMUNITY_MIN_SIZE`, `COMMUNITY_BREAKDOWN_LIMIT` in
`server/project_map.py`). `communities_total` and `communities_omitted` report
what the trim dropped. Community labels are orientation hints, not evidence:
on cem.hub, `UserRoleEnum`, `AbstractCronJob` and `LockWeeks` share one
unrelated label, and the untrimmed list was 128 entries, mostly singletons.
`top_hubs` is unchanged.

| Arg | Type | Notes |
|-----|------|-------|
| `repo` | string (required) | A registered `repo_id`. |

### `neighbors`
Exact traversal over chosen relation types inside one registered repo. It
returns **every** node reachable over the indexed edges of those relations
within `depth`, not a ranked top-k. This is the tool for roster questions that
have a structural answer: all subclasses of a base class, all implementors of
an interface, all importers of a module. On cem.hub, subclasses of
`AbstractCronJob` return the same 19 classes as a grep for `extends`.

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `node` | string | — (required) | Durable key, graph node id, or label. Labels match exactly, then case-insensitively, then as a bare method name (`reminderSubmitWeek` matches `.reminderSubmitWeek()`). A namespaced name (`App\Form\AbstractForm`, with or without a leading `\`) that matches nothing as written resolves by its short name, narrowed to nodes whose path ends with the namespace path minus its first segment when several share the name. `Class::method` resolves to the `.method()` node attached to that class by a `method` edge. Several matches all become seeds. On `node_not_found`, `suggestions` lists up to 8 closest labels. |
| `repo` | string | — (required) | A registered, enabled `repo_id`. The traversal never leaves it. |
| `relation` | string or string[] | — (required) | 1 to 16 relation names, e.g. `inherits`, `implements`, `imports`, `calls`. A name absent from the generation is an error that lists the names present. |
| `direction` | string | — (required) | `in`: edges whose target is the current node (subclasses for `inherits`, importers for `imports`). `out`: edges whose source is the current node (parents for `inherits`). `both`: either. |
| `depth` | integer | `1` | 1 to 16 hops. |
| `include_inferred` | boolean | `false` | Also follow non-EXTRACTED (INFERRED and AMBIGUOUS) edges. By default only EXTRACTED edges are followed. |
| `min_confidence_score` | number or null | `null` | 0 to 1, finite. Requires `include_inferred`. An INFERRED or AMBIGUOUS edge is followed only when its `confidence_score` is at least this value; a non-EXTRACTED edge with no finite score is not followed. EXTRACTED edges are always followed. Setting it without `include_inferred=true` is an error. A bool, string, NaN, infinity or out-of-range value is an error. |

The payload lists `seeds` and `nodes`, and echoes `include_inferred` and `min_confidence_score`.
Each node carries `depth`, a citation, and `via`, the edges that reached it
from the previous hop. A `via` entry is
`{"relation", "from", "confidence"}`, plus `confidence_score` (float) when the
edge carries a finite one and `also_seen` (int, the length of graphify's
collapsed weaker-evidence list) when that list is non-empty, and `lines`
(ascending ints, line 0 dropped) with `lines_file` when the edge has located
evidence. `lines` comes from graphify's `edge_lines`: the edge's own
`source_location` plus each `also_seen` entry from the same file, or with no
file. `lines_file` is the edge's `source_file`, as stored (repo-relative, like
node cards in this tool): normally the reached node's file for `direction=in`
and the `from` node's file for `out`. Parallel edges with the same `from`,
`relation` and `confidence` collapse into one entry that keeps the highest
score and the largest `also_seen` count, and the union of their `lines`. When
the collapsed edges were seen in different files (reciprocal edges under
`direction=both`), or the edge has no `source_file`, both keys are left out.
Citations still carry one line. `complete` is true
unless the 2000-node cap truncated the result (`truncated`). The cap counts
seeds and nodes together: a label matching more than 2000 nodes returns the
first 2000 seeds by key, no nodes, and `truncated: true`.
`frontier_exhausted` says the walk ran out of new nodes before the depth limit.
The complete-set note is emitted only then; otherwise `notes` says the result
is exact only within `depth`.
With `min_confidence_score` set, `notes` adds that non-EXTRACTED edges below the floor were not
followed, so the set is complete only over edges at or above it; `complete` is unchanged.
Nodes without a durable key are skipped and counted in `skipped_unkeyed`.

`reliability` is `exact` unless the request followed `calls`,
`indirect_call`, or non-EXTRACTED edges; then it is `partial` and `notes` says why.
Call edges are incomplete: which calls are resolved depends on the extractor
that built the repo. When a traversed call edge carries a `_resolver`
attribute, `notes` names that resolver and says untyped receivers, chained and
dynamic calls remain unresolved. A missing call edge is not evidence that no
call exists.

### `subclasses` and `importers`
`neighbors` with the relations and direction fixed, so the name alone says
what the tool answers. Same payload, same `node` resolution and `suggestions`.

| Tool | Relations | Direction | Depth | Extra args |
|------|-----------|-----------|-------|------------|
| `subclasses` | `inherits`, `implements` | `in` | 16 | `include_inferred` |
| `importers` | `imports`, `imports_from` | `in` | `depth` arg, default 1 | `depth` |

Only the relations the generation carries are traversed; none of them present
is an error. Both take `node` and `repo` (required).

### `route_handler`
The handler method of an HTTP route, with HTTP methods, route name, and access
guards. Routes are the `_kind: "http_route"` nodes graphify-php emits from
`#[Route]` attributes; routes declared in YAML/XML config are not indexed.

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `route` | string | — (required) | Full path, route name, or path prefix. |
| `repo` | string | — (required) | A registered, enabled `repo_id`. |

Resolution stops at the first tier that matches, reported in `match`: `path`
(exact `route_path`, else label), `route_name`, `path_pattern` (a route
`{placeholder}` matches any segment, its name ignored; a query placeholder
matches only a route placeholder), `path_prefix` (every route under the path),
then `ancestor_prefix` (the longest indexed routes whose path is a prefix of
the query; `notes` warns that the exact route may be missing from the index).
No match returns `resolved: false`, `node_not_found`, and up to 8 closest route
paths and names in `suggestions`.

Each route lists `guards` (`guarded_by` edges from the route node, i.e.
security.yaml `access_control` rules proved to match it) and its `handlers`.
Each handler carries `class`, `guards` (method- and class-level `#[IsGranted]`,
`scope` `method` or `class`) and `access_checks` (`checks_access` edges:
in-body `isGranted()`, `denyAccessUnlessGranted()` or configured `can*` calls,
with `call`, `kind` and `conditional`). `kind` is `framework` for `isGranted()`
and `denyAccessUnlessGranted()`, `pattern` for a name-matched helper (from the
edge's `check_kind`, else derived from `check_call`). The guard mechanism
(`attribute`) is read from the edge first. `coverage` splits routes into three
exclusive buckets: `guarded_or_framework_checked`, `pattern_check_only` (not
counted as checked: the index cannot see what the helper does) and
`no_indexed_check`. `no_indexed_check` does not mean unprotected: `notes`
always states what is not modelled. When the generation has no
`guarded_by` or no `checks_access` edges at all, `degraded` carries
`guards_not_indexed` or `access_checks_not_indexed`.

### `controller_outline`
Every route of a controller in source order, each with the same route card as
`route_handler`, plus each class's class-level guards and the same `coverage`.

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `target` | string | — (required) | Repo-relative or absolute controller file, a trailing path part (`TimeTracking/TeamController.php`), a directory, or a class name or FQCN. |
| `repo` | string | — (required) | A registered, enabled `repo_id`. |

`match` is `file`, `file_suffix`, `directory` or `class`. A miss returns up to 8
closest controller files in `suggestions`. At most 500 routes are reported
(`truncated`). A route without `route_schema` is listed under its own
`source_file`. A v2 route is listed under the files of its `handled_by` targets
(see Route contract v2). `route_count`, `coverage` and the 500 budget count each
route once, even when its handlers sit in two files and it is listed under both.

On a generation without `route_schema`, `notes` ends with a warning:
`guarded_or_framework_checked` counts any guard, including authentication-only
guards (`IS_AUTHENTICATED_*`) and `roles: []` access_control rules, so it is not
an authorization count.

### Route contract v2
A route node carrying `route_schema: 2` is read framework-neutrally. The
schema is decided per route node, so a repo or a generation can mix v2 and
older routes. A route without the marker keeps the reading described above.
The guard and check edges of a handler and its class are read as v2 when the
route or the handler is v2; a handler is v2 when any v2 route is `handled_by`
it. The result carries `route_schema: 2` when any route of the repo is v2.

Fields read from the graph:

| Element | Fields |
|---------|--------|
| `http_route` node | `provider`, `handler_kind`, `route_path`, `route_template`, `route_template_reason`, `declared_in`, `effective_guards`, `authorization_state`, `authorization_reason` |
| `access_guard` node | `guard_kind`, `guard_key`, `provider` (node ids are never parsed) |
| `guarded_by` edge | `guard_kind`, `provider`, `_via`, `guard_scope` |
| `checks_access` edge | `check_kind`, `guard_kind`, `provider`, `check_call` |
| `handled_by` edge | `_via`, `provider` |

Each v2 route card adds:

- `provider` and `handler_kind`: `method`, `closure` or `unresolved`. When the
  node has no valid `handler_kind`, it is derived: `method` with a `handled_by`
  edge, else `unresolved`. A `closure` or `unresolved` route has an empty
  `handlers` list. `controller_outline` lists it under its `declared_in` file.
- `route_template` and `route_template_reason` (`""` when nothing applies;
  `route-template-unparsed` comes with an empty template).
- `declared_in`, made repo-relative against the registered repo root. An
  absolute path outside the root, or with no root to check against, a Windows
  path (drive letter, backslash-rooted or UNC), and a relative path that
  leaves the repo become `""`, never the host path.
  The server passes the registered root to both `route_handler` and
  `controller_outline`. Every other path a v2 card emits follows the same
  rule: the card's and each handler's `source_file` and `citation`, guard and
  check citations, and the files `controller_outline` lists a route under. A
  card's or handler's `key` is `null` when the node's `source_file` is a host
  path, since the key embeds that path.
- `http_methods`: a list of strings; any other value counts as absent (`[]`).
- `effective_guards`, each with `guard`, `kind`, `key` and `provider`. An id is
  kept only when it resolves to an `access_guard` node of the same repo.
- `authorization_state` (`covered`, `no_proven_authorization` for the
  producer's `not_proven`, or `undecided`) and `authorization_reason`. A
  missing or unknown state counts as `undecided` with reason
  `authorization-state-missing`.
- `mesh_reason`: `""`, or the reason the mesh overrides the producer's state
  (see below).

Guards add `kind`, `provider`, `via` and `key`. Checks add `guard_kind` and
`provider`. Handlers add `via` and `provider`. Every v2 field must be a string,
or a list of strings for `effective_guards`. A value of any other type counts
as absent.

`check_kind` comes from the edge only: `framework`, anything else counts as
`pattern`. The `isGranted`/`denyAccessUnlessGranted` name fallback applies only
to unversioned routes.

Path matching reads `route_template`. `{name}` matches one segment, and trailing
`{name?}` segments may be left out, so `/user/{id?}` matches `/user` and
`/user/42`, and `/{slug?}` matches `/`. The full-path tier accepts `route_path`
or `route_template`. A route with an empty template is skipped by the wildcard
tier. The prefix tiers still list it through its `route_path`. Whenever the
wildcard tier runs while such a route exists in the repo, the result has
`complete: false` and `degraded` carries `route_template_missing`.

`coverage` puts each v2 route in the first matching bucket:

1. `undecided` when `mesh_reason` is set.
2. `authorization_covered`: `authorization_state` is `covered`.
3. `undecided`: state `undecided`. `undecided_reasons` counts each reason,
   preferring `mesh_reason`.
4. `framework_check_only`: a `checks_access` edge with `check_kind: framework`
   and `guard_kind: authorization`.
5. `authentication_only`: an effective guard of kind `authentication`, or a
   framework check of kind `authentication`.
6. `public_declared`: an effective guard of kind `public`.
7. `undecided`: a framework check of another `guard_kind`, such as `unknown`
   (an unresolved subject), and nothing above. Its reason is
   `access-check-kind-unknown`.
8. `pattern_check_only`: a `check_kind: pattern` edge and nothing above.
9. `no_indexed_check`: nothing above. This does not mean the route is open.

The mesh sets `mesh_reason`, overriding the producer's state, for producer data
that contradicts itself:

| `mesh_reason` | When |
|---------------|------|
| `guard-missing` | An `effective_guards` id resolves to no node, a node of another repo, or a node that is not an `access_guard`. `degraded` carries `effective_guard_unresolved`. |
| `producer-inconsistent` | `handler_kind` `method` without a `handled_by` edge, or `closure`/`unresolved` with one. `covered` with no effective guard of kind `authorization`. `not_proven` with an effective guard of kind `authorization`, or with empty or absent `effective_guards` while a `guarded_by` edge of kind `authorization` sits on the route, handler or class. A framework `checks_access` edge without a `guard_kind`, or with one outside the contract set (which also adds `route_field_invalid`). `degraded` carries `route_producer_inconsistent`. |

When a result holds both v2 and unversioned routes, `coverage` reports the v2
buckets and nests the legacy buckets under `legacy`. `routes` counts all of
them. `degraded` also carries `route_field_invalid` when a v2 field had the
wrong type or an `authorization_state`/`handler_kind` outside its enum, and `declared_in_outside_repo` when any v2 path was withheld. `controller_outline` reports it also for a path withheld while listing the repo's routes by file, so a route listed under no file still leaves the marker.

A result with no routes, such as a miss, takes its `coverage` shape from the
repo. When any route node of the repo is v2 (the result carries
`route_schema: 2`), `coverage` holds every v2 bucket and `routes` at `0`, with
`undecided_reasons: {}`. A repo without v2 route nodes keeps the legacy keys.

Notes avoid framework terms. The Symfony note on access_control rules,
firewalls and voters is chosen per result: it appears only when a route in that
result has `provider: symfony`. A laravel-only result in a mixed repo and a miss
carry no Symfony note.

### `import_cycles`
File-level circular imports inside one registered repo. The server builds the
repo's import subgraph and runs graphify's own `find_import_cycles` on it
(graphify 0.9.123 or later).

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `repo` | string | — (required) | A registered, enabled `repo_id`. |
| `max_length` | integer | `5` | 1 to 10. Longest cycle reported, in files. |
| `top` | integer | `20` | 1 to 200. Maximum number of cycles returned. |

Only `imports_from` and `re_exports` edges with both ends in the repo count:
JS/TS imports and Python `from … import`. Plain Python `import` and PHP `use`
are `imports` edges and are not covered, so an empty result for those proves
nothing. Type-only and deferred imports do not close a cycle; graphify's
`reverse_import` stamp does. An edge without `source_file` is ignored. A cycle
of length 1 is a file that imports itself.

The payload is `{repo, resolved, cycles, max_length, top, truncated,
generation_id, degraded}`. Each cycle is `{cycle, length, why}`: `cycle` lists
repo-relative files starting at the smallest path, shortest cycles first, and
`why` is `circular dependency`. The server asks graphify for `top + 1` cycles:
`truncated` is true when more than `top` exist within the searched length.
The first `top` are reported, minus any dropped by `cycle_path_outside_repo`,
so `cycles` can hold fewer than `top` while `truncated` is true.

`degraded` carries:

- `repo_not_registered`, `repo_not_in_current_generation`;
- `no_import_edges`: the repo has no `imports_from` or `re_exports` edge;
- `no_runtime_import_edges`: it has some, but none can close a cycle (all
  type-only or deferred without `reverse_import`, or without `source_file`);
- `cycle_path_outside_repo`: a cycle through a file outside the repo root was
  dropped;
- `cycle_search_limited`: one strongly connected component of the file graph
  has more than 200 files, so only cycles of length <= 2 were searched.

`top` bounds the output, not graphify's search, hence the 200-file guard.
Measured 2026-12-01 on graphify 0.9.123: the largest live component is 39
files (cryengine.launcher), and every call took under 0.35 s up to
`max_length` 10. A synthetic sparse 200-file component takes 0.51 s, 400
files 1.37 s, 800 files 4.19 s. Results are cached per generation, repo,
`max_length` and `top`; a new generation clears the cache.

### `context_pack`
Evidence cards (citations, snippets, confidence) for a goal, truncated to a
token budget without ever splitting a card mid-way.

| Arg | Type | Default | Notes |
|-----|------|---------|-------|
| `goal` | string | — (required) | What you are trying to do. |
| `scope` | string | — | Same scope grammar as `search`. |
| `token_budget` | integer | server default | Hard cap on returned card volume. |
| `cwd` | string | — | Same contract as `search`'s `cwd`: "Absolute path of the project directory this call is about, used to resolve scope='current'. Pass it on every call — one session can move between projects. Omit it only with an explicit scope ('all' or 'repo:<id>'); a directory outside registry.json is refused." |

## Registering with a client

Stdio (unchanged, one process per client session):

```json
{
  "mcpServers": {
    "graphify-mesh": {
      "command": "graphify-mesh-server",
      "env": { "GRAPHIFY_MESH_ROOT": "/path/to/your/workspace/graph-mesh" }
    }
  }
}
```

HTTP (one shared daemon, started separately — see
[`setup.md`](setup.md#8-running-the-shared-http-daemon) for the operator
walkthrough):

```json
{
  "mcpServers": {
    "graphify-mesh": {
      "type": "http",
      "url": "http://127.0.0.1:19744/mcp",
      "headers": { "Authorization": "Bearer <token>" }
    }
  }
}
```

Every call to `search` or `context_pack` against an HTTP daemon must pass
`cwd`: with one process serving many sessions there is no per-session cwd for
`scope='current'` to fall back to, and an absent `cwd` fails closed with an
error naming the fix (pass `cwd`, or use `scope='repo:<id>'`).

You can also invoke the module directly (useful before an install, with the
package on `PYTHONPATH`):

```bash
PYTHONPATH=src python -m graphify_mesh.server.server
PYTHONPATH=src python -m graphify_mesh.server.server --transport http
```
