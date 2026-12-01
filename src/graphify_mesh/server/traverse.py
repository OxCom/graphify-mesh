"""`neighbors` tool: exact, complete traversal over chosen relation types
inside ONE registered repo of the current generation.

`search` / `context_pack` answer "what is relevant" with a ranked top-k, so
they cannot answer "which classes extend X" or "who imports this module":
a top-k cut silently drops the tail, and the caller cannot tell a short
answer from a truncated one. This module follows EVERY indexed edge of the
requested relations out to the requested depth, and says so in the payload
(`complete`, `truncated`, `reliability`, `notes`) so an answer built on it
can state exactly what it rests on.

Traversal stays inside `repo`: the structural graph carries no cross-repo
edges (invariant 1 in `docs/architecture.md`), and a neighbor whose node
belongs to another repo is skipped rather than followed. Ordering is
deterministic — every frontier and result list is sorted by durable key,
never dict/set iteration order. Argument validation lives in `server.py`
with the other `_validate_*` helpers; this module assumes validated input.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field

from graphify.build import edge_lines

from graphify_mesh.server import ranking
from graphify_mesh.server.citation import citation
from graphify_mesh.server.store import Generation

# Depth ceiling for one call. Hierarchies and import chains deeper than this
# are rare; the ceiling bounds per-call work for a hostile `depth`.
MAX_DEPTH = 16
DEFAULT_DEPTH = 1

# Hard cap on reported nodes, seeds included: seeds plus traversed nodes never
# exceed it. Past this the result is marked `truncated` and `complete` is
# false — the payload stays bounded and never claims a completeness it does
# not have.
MAX_TRAVERSAL_NODES = 2000

# Bounds on the `relation` argument: count per call and length per name.
MAX_RELATIONS = 16
MAX_RELATION_LENGTH = 64

DIRECTION_IN = "in"
DIRECTION_OUT = "out"
DIRECTION_BOTH = "both"
DIRECTIONS = (DIRECTION_IN, DIRECTION_OUT, DIRECTION_BOTH)

RELIABILITY_EXACT = "exact"
RELIABILITY_PARTIAL = "partial"

# Relations the upstream extractor resolves only partly: which calls produce
# an edge depends on the extractor that built the repo. A missing edge of
# these relations is therefore not evidence of a missing call.
PARTIAL_RELATIONS = frozenset({"calls", "indirect_call"})

NOTE_COMPLETE_SET = (
    "Result is the complete set of nodes reachable over the INDEXED edges of the "
    "requested relations in the published generation, not a ranked top-k."
)
NOTE_DEPTH_BOUNDED = (
    "Exact for the nodes within depth {depth}; the frontier was not exhausted, so "
    "deeper nodes may exist. Raise depth (max {max_depth}) for the full set."
)
NOTE_PARTIAL_RELATIONS = (
    "calls/indirect_call edges are incomplete: which calls are resolved depends on the "
    "extractor that built the repo. Absence of an edge is not evidence of no call; "
    "impact answers must not rest on these relations."
)
NOTE_RESOLVER = (
    "Some call edges come from resolver '{name}' (typed receivers resolved); untyped "
    "receivers, chained and dynamic calls remain unresolved."
)
NOTE_INFERRED = (
    "Non-EXTRACTED (INFERRED/AMBIGUOUS) edges were followed; they are extractor guesses, "
    "not resolved references."
)
NOTE_SCORE_FLOOR = (
    "Non-EXTRACTED edges with confidence_score below {floor}, or without a finite score, "
    "were not followed; the set is complete only over edges at or above the floor."
)
NOTE_TRUNCATED = (
    "Result was truncated at the node cap, which counts seeds and nodes together; the set "
    "is incomplete and must not be read as the full roster."
)
NOTE_UNKEYED_SKIPPED = (
    "Nodes without a source_file or label have no durable key (external/vendor stub "
    "nodes with an empty source_file land here) and were neither reported nor "
    "traversed through; see skipped_unkeyed."
)


@dataclass
class NeighborsResult:
    resolved: bool
    repo: str
    relations: list[str]
    direction: str
    depth: int
    include_inferred: bool
    min_confidence_score: float | None = None
    generation_id: str | None = None
    seeds: list[dict] = field(default_factory=list)
    nodes: list[dict] = field(default_factory=list)
    truncated: bool = False
    frontier_exhausted: bool = False
    skipped_unkeyed: int = 0
    degraded: list[str] = field(default_factory=list)
    # `_resolver` values seen on traversed calls/indirect_call edges (data only).
    resolvers: set[str] = field(default_factory=set)
    # Closest labels in the repo, filled only on node_not_found.
    suggestions: list[str] = field(default_factory=list)

    @property
    def reliability(self) -> str:
        if self.include_inferred or PARTIAL_RELATIONS.intersection(self.relations):
            return RELIABILITY_PARTIAL
        return RELIABILITY_EXACT

    @property
    def notes(self) -> list[str]:
        if not self.resolved:
            notes = []
        elif self.truncated:
            notes = [NOTE_TRUNCATED]
        elif self.frontier_exhausted:
            notes = [NOTE_COMPLETE_SET]
        else:
            notes = [NOTE_DEPTH_BOUNDED.format(depth=self.depth, max_depth=MAX_DEPTH)]
        if PARTIAL_RELATIONS.intersection(self.relations):
            notes.append(NOTE_PARTIAL_RELATIONS)
            notes.extend(NOTE_RESOLVER.format(name=name) for name in sorted(self.resolvers))
        if self.include_inferred:
            notes.append(NOTE_INFERRED)
        if self.min_confidence_score is not None:
            notes.append(NOTE_SCORE_FLOOR.format(floor=self.min_confidence_score))
        if self.skipped_unkeyed:
            notes.append(NOTE_UNKEYED_SKIPPED)
        return notes

    def as_dict(self) -> dict:
        return {
            "resolved": self.resolved,
            "repo": self.repo,
            "relations": self.relations,
            "direction": self.direction,
            "depth": self.depth,
            "include_inferred": self.include_inferred,
            "min_confidence_score": self.min_confidence_score,
            "generation_id": self.generation_id,
            "seeds": self.seeds,
            "nodes": self.nodes,
            "count": len(self.nodes),
            "truncated": self.truncated,
            "frontier_exhausted": self.frontier_exhausted,
            "complete": self.resolved and not self.truncated,
            "reliability": self.reliability,
            "skipped_unkeyed": self.skipped_unkeyed,
            "notes": self.notes,
            "degraded": self.degraded,
            "suggestions": self.suggestions,
        }


def _resolve_seeds(node_arg: str, repo: str, generation: Generation) -> list[str]:
    """Seed node ids for `node_arg`, restricted to `repo`: a durable key, then
    a graph node id, then the label tiers of `_label_seeds`. A namespaced
    name (`App\\Form\\AbstractForm`, a leading `\\`, or `Class::method`) that
    matches nothing as written is retried by its short name, narrowed by the
    namespace path when several nodes share that short name."""
    for candidate in (generation.node_id_by_key.get(node_arg), node_arg):
        if candidate is None:
            continue
        node = generation.node_by_id.get(candidate)
        if node is not None and node.get("repo") == repo:
            return [candidate]
    repo_node_ids = generation.nodes_by_repo.get(repo, [])
    seeds = _label_seeds(node_arg, repo_node_ids, generation)
    if seeds:
        return seeds
    class_part, sep, method = node_arg.partition("::")
    class_part = class_part.strip().lstrip("\\")
    if sep:
        classes = _class_seeds(class_part, repo_node_ids, generation)
        return _methods_of(classes, method.strip().removesuffix("()"), generation)
    if class_part != node_arg:
        return _class_seeds(class_part, repo_node_ids, generation)
    if "\\" in node_arg:
        return _class_seeds(node_arg, repo_node_ids, generation)
    return []


def _label_seeds(node_arg: str, repo_node_ids: list[str], generation: Generation) -> list[str]:
    """An exact label, then a case-insensitive label / `norm_label` match,
    then a bare method name matched as `.name()`. Every node matching at the
    first tier that matches anything is returned."""
    exact = [nid for nid in repo_node_ids if generation.node_by_id[nid].get("label") == node_arg]
    if exact:
        return exact
    folded = node_arg.lower()
    matched = [
        nid
        for nid in repo_node_ids
        if str(generation.node_by_id[nid].get("label") or "").lower() == folded
        or generation.node_by_id[nid].get("norm_label") == folded
    ]
    if matched:
        return matched
    # graphify labels methods `.name()`, so a bare method name like
    # `reminderSubmitWeek` would otherwise never resolve.
    method_label = f".{node_arg}()"
    return [nid for nid in repo_node_ids if generation.node_by_id[nid].get("label") == method_label]


def _class_seeds(fqcn: str, repo_node_ids: list[str], generation: Generation) -> list[str]:
    """Nodes for a namespaced class name. graphify labels a class by its short
    name, so the short name is matched; when several nodes share it, the ones
    whose source path ends with the namespace path (PSR-4: `App\\Form\\X` ->
    `.../Form/X.php`, the vendor prefix dropped) win, if any do."""
    parts = [part for part in fqcn.strip().lstrip("\\").split("\\") if part]
    if not parts:
        return []
    candidates = _label_seeds(parts[-1], repo_node_ids, generation)
    if len(candidates) <= 1 or len(parts) == 1:
        return candidates
    suffix = "/".join(parts[1:]).lower()
    narrowed = []
    for nid in candidates:
        stem = str(generation.node_by_id[nid].get("source_file") or "").lower()
        stem = stem.rsplit(".", 1)[0]
        if stem == suffix or stem.endswith("/" + suffix):
            narrowed.append(nid)
    return narrowed or candidates


def _methods_of(class_ids: list[str], method: str, generation: Generation) -> list[str]:
    """Method nodes labelled `.method()` that a `method` edge attaches to one
    of `class_ids`."""
    label = f".{method}()"
    found: set[str] = set()
    for class_id in class_ids:
        for neighbor_id, link in generation.adjacency.get(class_id, []):
            if link.get("relation") != "method" or link.get("source") != class_id:
                continue
            if generation.node_by_id.get(neighbor_id, {}).get("label") == label:
                found.add(neighbor_id)
    return sorted(found)


def near_labels(node_arg: str, repo: str, generation: Generation, limit: int = 8) -> list[str]:
    """Distinct labels in `repo` closest to `node_arg` (its short name for a
    namespaced or `Class::method` argument), for a caller to retry with after
    node_not_found."""
    short = node_arg.split("::", 1)[0].strip().rstrip("\\").rsplit("\\", 1)[-1]
    short = short or node_arg
    labels = sorted(
        {
            str(generation.node_by_id[nid].get("label") or "")
            for nid in generation.nodes_by_repo.get(repo, [])
        }
        - {""}
    )
    folded = {label.lower(): label for label in labels}
    close = difflib.get_close_matches(short.lower(), list(folded), n=limit, cutoff=0.6)
    return [folded[label] for label in close]


def _node_card(node_id: str, key: str, repo: str, generation: Generation) -> dict:
    node = generation.node_by_id.get(node_id, {})
    source_file = node.get("source_file") or ""
    return {
        "key": key,
        "label": node.get("label", ""),
        "source_file": source_file,
        "citation": citation(repo, source_file, node),
    }


def _edge_matches(
    link: dict,
    current: str,
    direction: str,
    relations: frozenset[str],
    include_inferred: bool,
    min_confidence_score: float | None = None,
) -> bool:
    if link.get("relation") not in relations:
        return False
    if not ranking.edge_followable(link, include_inferred, min_confidence_score):
        return False
    # Adjacency is built undirected (each link listed under both endpoints),
    # so orientation is read back off the link itself.
    if direction == DIRECTION_OUT:
        return link.get("source") == current
    if direction == DIRECTION_IN:
        return link.get("target") == current
    return True


def _also_seen_count(link: dict) -> int:
    """Length of graphify's `also_seen` list (collapsed weaker duplicate
    evidence), 0 when absent or not a list."""
    also_seen = link.get("also_seen")
    return len(also_seen) if isinstance(also_seen, list) else 0


# Per via key: (max score, max also_seen count, union of edge lines, the
# source_file of every link that contributed a line).
Evidence = tuple[float | None, int, frozenset[int], frozenset[str]]


def _link_lines(link: dict) -> tuple[list[int], str]:
    """graphify's `edge_lines` (every line of the edge's own source_file where
    it was seen), without line 0 or below, which no citation accepts either;
    plus that file, raw, as node cards render source_file."""
    lines = [line for line in edge_lines(link) if line >= 1]
    return lines, str(link.get("source_file") or "")


def _merge_evidence(
    current: Evidence | None,
    score: float | None,
    also_seen: int,
    lines: list[int],
    source_file: str,
) -> Evidence:
    """Collapse parallel links sharing one (from, relation, confidence) via
    key: keep the max score and the max also_seen count, union the lines and
    their files, so the result does not depend on adjacency order."""
    files = frozenset({source_file}) if lines else frozenset()
    if current is None:
        return score, also_seen, frozenset(lines), files
    best_score, best_seen, best_lines, best_files = current
    if score is not None and (best_score is None or score > best_score):
        best_score = score
    return best_score, max(best_seen, also_seen), best_lines.union(lines), best_files | files


def _via_entry(from_key: str, relation: str, confidence: str, evidence: Evidence) -> dict:
    score, also_seen, lines, files = evidence
    entry: dict = {"relation": relation, "from": from_key, "confidence": confidence}
    if score is not None:
        entry["confidence_score"] = score
    if also_seen:
        entry["also_seen"] = also_seen
    # A via key carries no direction or file: lines of links seen in two
    # files (reciprocal links under direction=both), or in no file, are
    # not attributable and are left out.
    if lines and len(files) == 1 and "" not in files:
        entry["lines"] = sorted(lines)
        entry["lines_file"] = next(iter(files))
    return entry


def neighbors(
    node_arg: str,
    repo: str,
    relations: list[str],
    direction: str,
    depth: int,
    include_inferred: bool,
    generation: Generation,
    min_confidence_score: float | None = None,
) -> NeighborsResult:
    """Breadth-first traversal from every seed matching `node_arg` in `repo`.
    `relations` must already be sorted, deduplicated and known to exist in
    `generation.relations` (the server checks both)."""
    result = NeighborsResult(
        resolved=False,
        repo=repo,
        relations=relations,
        direction=direction,
        depth=depth,
        include_inferred=include_inferred,
        min_confidence_score=min_confidence_score,
        generation_id=generation.generation_id,
    )
    if not generation.nodes_by_repo.get(repo):
        result.degraded = ["repo_not_in_current_generation"]
        return result

    seed_ids = [
        nid
        for nid in _resolve_seeds(node_arg, repo, generation)
        if nid in generation.key_by_node_id
    ]
    if not seed_ids:
        result.degraded = ["node_not_found"]
        result.suggestions = near_labels(node_arg, repo, generation)
        return result
    result.resolved = True

    key_of = generation.key_by_node_id
    seed_ids.sort(key=lambda nid: key_of[nid])
    if len(seed_ids) > MAX_TRAVERSAL_NODES:
        # The seeds alone fill the cap: report the deterministic first slice
        # and stop, since no room is left for a single traversed node.
        seed_ids = seed_ids[:MAX_TRAVERSAL_NODES]
        result.truncated = True
    result.seeds = [_node_card(nid, key_of[nid], repo, generation) for nid in seed_ids]
    if result.truncated:
        return result

    relation_set = frozenset(relations)
    visited: set[str] = set(seed_ids)
    unkeyed: set[str] = set()
    frontier = seed_ids
    for level in range(1, depth + 1):
        # node_id -> {(from_key, relation, confidence): Evidence}: every
        # matching edge from the previous level into a newly reached node,
        # parallel links collapsed per via key.
        reached: dict[str, dict[tuple[str, str, str], Evidence]] = {}
        reached_resolvers: dict[str, set[str]] = {}
        for current in frontier:
            for neighbor_id, link in generation.adjacency.get(current, []):
                if neighbor_id in visited:
                    continue
                if not _edge_matches(
                    link, current, direction, relation_set, include_inferred, min_confidence_score
                ):
                    continue
                neighbor = generation.node_by_id.get(neighbor_id)
                if neighbor is None or neighbor.get("repo") != repo:
                    continue
                if neighbor_id not in key_of:
                    unkeyed.add(neighbor_id)
                    continue
                resolver = link.get("_resolver")
                if resolver and link["relation"] in PARTIAL_RELATIONS:
                    reached_resolvers.setdefault(neighbor_id, set()).add(str(resolver))
                confidence = link.get("confidence", ranking.CONFIDENCE_EXTRACTED)
                via_key = (key_of[current], link["relation"], confidence)
                evidence = reached.setdefault(neighbor_id, {})
                evidence[via_key] = _merge_evidence(
                    evidence.get(via_key),
                    ranking.edge_confidence_score(link),
                    _also_seen_count(link),
                    *_link_lines(link),
                )
        if not reached:
            result.frontier_exhausted = True
            break
        next_ids = sorted(reached, key=lambda nid: key_of[nid])
        room = MAX_TRAVERSAL_NODES - len(result.seeds) - len(result.nodes)
        if len(next_ids) > room:
            next_ids = next_ids[:room]
            result.truncated = True
        for nid in next_ids:
            result.resolvers.update(reached_resolvers.get(nid, ()))
            card = _node_card(nid, key_of[nid], repo, generation)
            card["depth"] = level
            card["via"] = [
                _via_entry(from_key, rel, conf, reached[nid][(from_key, rel, conf)])
                for from_key, rel, conf in sorted(reached[nid])
            ]
            result.nodes.append(card)
        visited.update(next_ids)
        if result.truncated:
            break
        frontier = next_ids
    result.skipped_unkeyed = len(unkeyed)
    return result
