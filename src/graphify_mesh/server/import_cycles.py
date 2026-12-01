"""`import_cycles` tool: file-level circular imports inside ONE registered repo.

Cycle detection is graphify's own `graphify.analyze.find_import_cycles`
(graphify >= 0.9.123), called on an import-only subgraph of the repo built
from the generation's adjacency. That function reads only `imports_from` and
`re_exports` edges: JS/TS imports and Python `from x import y`. A plain Python
`import x` and a PHP `use` are `imports` edges and are not covered.

The subgraph is an `nx.MultiDiGraph`: parallel links between one node pair
must all reach graphify, or a `type_only` link could overwrite a runtime one.
Argument validation lives in `server.py`; this module assumes valid input.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import networkx as nx
from graphify.analyze import find_import_cycles

from graphify_mesh.server.routes import repo_path
from graphify_mesh.server.store import Generation

IMPORT_CYCLE_RELATIONS = frozenset({"imports_from", "re_exports"})

DEFAULT_MAX_LENGTH = 5
MAX_MAX_LENGTH = 10
DEFAULT_TOP = 20
MAX_TOP = 200

# `top` bounds the output, not the search: graphify enumerates cycles per
# length over every strongly connected component of the file graph. Above
# this many files in one component only cycles of length <= 2 are searched.
# Measured 2026-12-01 in Docker on graphify 0.9.123: the largest live
# component is 39 files (cryengine.launcher), every other repo 5 or fewer;
# a synthetic sparse 200-file component takes 0.51 s at max_length 10,
# 400 files 1.37 s, 800 files 4.19 s.
MAX_SEARCH_SCC = 200
LIMITED_MAX_LENGTH = 2

# Fixed `degraded` markers.
MARK_NO_IMPORT_EDGES = "no_import_edges"
MARK_NO_RUNTIME_IMPORT_EDGES = "no_runtime_import_edges"
MARK_PATH_OUTSIDE_REPO = "cycle_path_outside_repo"
MARK_SEARCH_LIMITED = "cycle_search_limited"

# Link attributes `find_import_cycles` reads.
_EDGE_ATTRS = ("relation", "source_file", "deferred", "type_only", "reverse_import")

# Results per (generation, repo, max_length, top, repo_root). Only the
# generation being served keeps entries: a call with another Generation
# object clears the cache, so it is dropped with the generation it was
# computed from. Identity, not generation_id: one id names one graph only
# while that generation is loaded.
MAX_CACHE_ENTRIES = 256
_cache_lock = threading.Lock()
_cache_generation: Generation | None = None
_cache: OrderedDict[tuple[str, int, int, str | None], ImportCyclesResult] = OrderedDict()


@dataclass
class ImportCyclesResult:
    repo: str
    resolved: bool
    max_length: int
    top: int
    cycles: list[dict] = field(default_factory=list)
    generation_id: str | None = None
    degraded: list[str] = field(default_factory=list)
    truncated: bool = False

    def as_dict(self) -> dict:
        return {
            "repo": self.repo,
            "resolved": self.resolved,
            "cycles": [dict(cycle) for cycle in self.cycles],
            "max_length": self.max_length,
            "top": self.top,
            "truncated": self.truncated,
            "generation_id": self.generation_id,
            "degraded": sorted(self.degraded),
        }


def _import_subgraph(repo: str, generation: Generation) -> nx.MultiDiGraph:
    """Every `imports_from`/`re_exports` link with both endpoints in `repo`,
    each link once (adjacency lists it under both endpoints)."""
    graph = nx.MultiDiGraph()
    seen: set[int] = set()
    node_by_id = generation.node_by_id
    for node_id in generation.nodes_by_repo.get(repo, []):
        for _, link in generation.adjacency.get(node_id, []):
            if link.get("relation") not in IMPORT_CYCLE_RELATIONS or id(link) in seen:
                continue
            seen.add(id(link))
            src, dst = link.get("source"), link.get("target")
            src_node, dst_node = node_by_id.get(src), node_by_id.get(dst)
            if src_node is None or dst_node is None:
                continue
            if src_node.get("repo") != repo or dst_node.get("repo") != repo:
                continue
            for end_id, end in ((src, src_node), (dst, dst_node)):
                if end_id not in graph:
                    graph.add_node(end_id, source_file=end.get("source_file") or "")
            graph.add_edge(src, dst, **{k: link[k] for k in _EDGE_ATTRS if k in link})
    return graph


def _file_graph(graph: nx.MultiDiGraph) -> nx.DiGraph:
    """The file-level digraph `find_import_cycles` searches, rebuilt with the
    same rules (graphify 0.9.123 analyze.py): only to size the search and to
    tell "no runtime edge" from "no cycle". The cycles themselves always come
    from graphify."""
    files = nx.DiGraph()
    for u, v, data in graph.edges(data=True):
        forward = not data.get("deferred") and not data.get("type_only")
        reverse = bool(data.get("reverse_import"))
        own = data.get("source_file", "")
        if not (forward or reverse) or not isinstance(own, str) or not own:
            continue
        u_file = graph.nodes[u].get("source_file", "")
        v_file = graph.nodes[v].get("source_file", "")
        if u_file == own:
            other = v_file
        elif v_file == own:
            other = u_file
        else:
            other = v_file if v_file and v_file != own else u_file
        if not other:
            continue
        if forward:
            files.add_edge(own, other)
        if reverse:
            files.add_edge(other, own)
    return files


def _compute(
    repo: str, generation: Generation, max_length: int, top: int, repo_root: str | None
) -> ImportCyclesResult:
    result = ImportCyclesResult(
        repo=repo,
        resolved=False,
        max_length=max_length,
        top=top,
        generation_id=generation.generation_id,
    )
    if not generation.nodes_by_repo.get(repo):
        result.degraded = ["repo_not_in_current_generation"]
        return result
    result.resolved = True
    graph = _import_subgraph(repo, generation)
    if graph.number_of_edges() == 0:
        result.degraded = [MARK_NO_IMPORT_EDGES]
        return result
    files = _file_graph(graph)
    if files.number_of_edges() == 0:
        result.degraded = [MARK_NO_RUNTIME_IMPORT_EDGES]
        return result
    search_length = max_length
    largest = max((len(c) for c in nx.strongly_connected_components(files)), default=0)
    if largest > MAX_SEARCH_SCC and max_length > LIMITED_MAX_LENGTH:
        search_length = LIMITED_MAX_LENGTH
        result.degraded.append(MARK_SEARCH_LIMITED)
    # One cycle past `top` tells a full answer from a cut one.
    records = find_import_cycles(graph, max_cycle_length=search_length, top_n=top + 1)
    result.truncated = len(records) > top
    markers: set[str] = set()
    for record in records[:top]:
        paths = [repo_path(str(path), repo_root, markers) for path in record["cycle"]]
        if not all(paths):
            # A cycle through a withheld host path is dropped, not half-shown.
            result.degraded.append(MARK_PATH_OUTSIDE_REPO)
            continue
        result.cycles.append({"cycle": paths, "length": record["length"], "why": record["why"]})
    result.degraded = sorted(set(result.degraded))
    return result


def import_cycles(
    repo: str,
    generation: Generation,
    max_length: int,
    top: int,
    repo_root: str | None = None,
) -> ImportCyclesResult:
    """Cycles for `repo`, cached per (generation, repo, max_length, top, root).

    `truncated` is true when graphify found more than `top` cycles within the
    searched length. The first `top` are reported, minus any dropped for a
    path outside the repo root, so `cycles` can be shorter than `top` while
    `truncated` is true."""
    global _cache_generation
    key = (repo, max_length, top, repo_root)
    with _cache_lock:
        if _cache_generation is not generation:
            _cache.clear()
            _cache_generation = generation
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached
    result = _compute(repo, generation, max_length, top, repo_root)
    with _cache_lock:
        if _cache_generation is generation:
            _cache[key] = result
            while len(_cache) > MAX_CACHE_ENTRIES:
                _cache.popitem(last=False)
    return result


def clear_cache() -> None:
    """Drop every cached result (tests)."""
    global _cache_generation
    with _cache_lock:
        _cache.clear()
        _cache_generation = None
