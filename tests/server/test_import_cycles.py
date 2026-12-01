"""`import_cycles` tool: file-level circular imports inside one registered
repo, through graphify's own `find_import_cycles`, wired through
`GraphifyMeshServer.call_tool`."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import pytest
from conftest import (
    build_generation,
    fake_embed_query_fn,
    make_link,
    make_node,
    registry_repo,
    write_registry,
)

from graphify_mesh.server import import_cycles
from graphify_mesh.server.config import ServerConfig
from graphify_mesh.server.server import GraphifyMeshServer

REPO = "app.web"
OTHER = "app.other"
ABSENT = "app.absent"


def _file(repo: str, path: str) -> dict:
    return make_node(repo, path.rsplit("/", 1)[-1], path, node_id=f"{repo}:{path}")


def _imp(src: str, dst: str, repo: str = REPO, relation: str = "imports_from", **flags) -> dict:
    link = make_link(f"{repo}:{src}", f"{repo}:{dst}", relation=relation)
    link["source_file"] = src
    link.update(flags)
    return link


FILES = ["a.ts", "b.ts", "c.ts", "d.ts", "e.ts", "f.ts", "g.ts", "h.ts", "i.ts"]
NODES = [_file(REPO, f"src/{name}") for name in FILES] + [_file(OTHER, "src/x.ts")]
LINKS = [
    # 2-file cycle.
    _imp("src/a.ts", "src/b.ts"),
    _imp("src/b.ts", "src/a.ts"),
    # 3-file cycle, one leg a re-export.
    _imp("src/c.ts", "src/d.ts"),
    _imp("src/d.ts", "src/e.ts"),
    _imp("src/e.ts", "src/c.ts", relation="re_exports"),
    # The way back is type-only: erased at compile time, no cycle.
    _imp("src/f.ts", "src/g.ts"),
    _imp("src/g.ts", "src/f.ts", type_only=True),
    # A type-only and a runtime link on the same pair: the runtime one still
    # counts, so the subgraph must keep parallel links.
    _imp("src/h.ts", "src/i.ts", type_only=True),
    _imp("src/h.ts", "src/i.ts"),
    _imp("src/i.ts", "src/h.ts"),
    # Cross-repo link pair (forbidden shape): ignored.
    {
        **make_link(f"{REPO}:src/a.ts", f"{OTHER}:src/x.ts", relation="imports_from"),
        "source_file": "src/a.ts",
    },
    {
        **make_link(f"{OTHER}:src/x.ts", f"{REPO}:src/a.ts", relation="imports_from"),
        "source_file": "src/x.ts",
    },
]


@pytest.fixture(autouse=True)
def _fresh_cache():
    import_cycles.clear_cache()
    yield
    import_cycles.clear_cache()


def _server(tmp_path: Path, nodes=NODES, links=LINKS) -> GraphifyMeshServer:
    registry_path = tmp_path / "bin" / "registry.json"
    write_registry(
        registry_path,
        [
            registry_repo(REPO, tmp_path / "web"),
            registry_repo(OTHER, tmp_path / "other"),
            registry_repo(ABSENT, tmp_path / "absent"),
        ],
    )
    config = ServerConfig.from_env(mesh_root=tmp_path, registry_path=registry_path)
    server = GraphifyMeshServer(config, cwd=tmp_path, embed_query_fn=fake_embed_query_fn())
    generation = build_generation(nodes, links)
    server._generation = lambda: generation  # type: ignore[method-assign]
    return server


def _call(server, **arguments) -> dict:
    result = server.call_tool("import_cycles", arguments)
    assert result["isError"] is False, result["content"][0]["text"]
    return json.loads(result["content"][0]["text"])


def _error(server, **arguments) -> str:
    result = server.call_tool("import_cycles", arguments)
    assert result["isError"] is True
    return result["content"][0]["text"]


def _cycles(payload: dict) -> list[list[str]]:
    return sorted((c["cycle"] for c in payload["cycles"]), key=lambda c: (len(c), c))


def test_finds_two_and_three_file_cycles_only(tmp_path):
    payload = _call(_server(tmp_path), repo=REPO)
    assert payload["resolved"] is True
    assert _cycles(payload) == [
        ["src/a.ts", "src/b.ts"],
        ["src/h.ts", "src/i.ts"],
        ["src/c.ts", "src/d.ts", "src/e.ts"],
    ]
    assert {c["length"] for c in payload["cycles"]} == {2, 3}
    assert {c["why"] for c in payload["cycles"]} == {"circular dependency"}
    assert payload["max_length"] == import_cycles.DEFAULT_MAX_LENGTH
    assert payload["top"] == import_cycles.DEFAULT_TOP
    assert payload["truncated"] is False
    assert payload["generation_id"] == "gen-test-1"
    assert payload["degraded"] == []


def test_max_length_and_top_bound_the_result(tmp_path):
    server = _server(tmp_path)
    short = _call(server, repo=REPO, max_length=2)
    assert _cycles(short) == [["src/a.ts", "src/b.ts"], ["src/h.ts", "src/i.ts"]]
    one = _call(server, repo=REPO, top=1)
    assert len(one["cycles"]) == 1
    assert one["truncated"] is True
    # Exactly `top` cycles exist: nothing was cut.
    exact = _call(server, repo=REPO, top=3)
    assert len(exact["cycles"]) == 3
    assert exact["truncated"] is False


def test_other_repo_cycle_is_not_reported_and_cross_repo_links_are_ignored(tmp_path):
    payload = _call(_server(tmp_path), repo=OTHER)
    # app.other has a node but no import link inside the repo.
    assert payload["cycles"] == []
    assert payload["degraded"] == [import_cycles.MARK_NO_IMPORT_EDGES]


def test_repo_with_only_php_style_imports_is_marked(tmp_path):
    nodes = [_file(REPO, "src/A.php"), _file(REPO, "src/B.php")]
    links = [
        _imp("src/A.php", "src/B.php", relation="imports"),
        _imp("src/B.php", "src/A.php", relation="imports"),
    ]
    payload = _call(_server(tmp_path, nodes, links), repo=REPO)
    assert payload["resolved"] is True
    assert payload["cycles"] == []
    assert payload["degraded"] == ["no_import_edges"]


def test_absolute_paths_render_repo_relative_and_outside_paths_drop_the_cycle(tmp_path):
    root = tmp_path / "web"
    inside = [_file(REPO, f"{root}/src/a.ts"), _file(REPO, f"{root}/src/b.ts")]
    outside = [_file(REPO, "/elsewhere/p.ts"), _file(REPO, "/elsewhere/q.ts")]
    links = [
        _imp(f"{root}/src/a.ts", f"{root}/src/b.ts"),
        _imp(f"{root}/src/b.ts", f"{root}/src/a.ts"),
        _imp("/elsewhere/p.ts", "/elsewhere/q.ts"),
        _imp("/elsewhere/q.ts", "/elsewhere/p.ts"),
    ]
    payload = _call(_server(tmp_path, inside + outside, links), repo=REPO)
    assert _cycles(payload) == [["src/a.ts", "src/b.ts"]]
    assert payload["degraded"] == [import_cycles.MARK_PATH_OUTSIDE_REPO]
    # Two cycles exist; with top=1 the answer is cut whichever one comes first.
    cut = _call(_server(tmp_path, inside + outside, links), repo=REPO, top=1)
    assert cut["truncated"] is True
    assert len(cut["cycles"]) <= 1


def test_unregistered_repo(tmp_path):
    payload = _call(_server(tmp_path), repo="not.registered")
    assert payload["resolved"] is False
    assert payload["cycles"] == []
    assert payload["degraded"] == ["repo_not_registered"]


def test_registered_repo_missing_from_generation(tmp_path):
    payload = _call(_server(tmp_path), repo=ABSENT)
    assert payload["resolved"] is False
    assert payload["degraded"] == ["repo_not_in_current_generation"]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"repo": ""},
        {"repo": 3},
        {"repo": REPO, "max_length": 0},
        {"repo": REPO, "max_length": import_cycles.MAX_MAX_LENGTH + 1},
        {"repo": REPO, "max_length": True},
        {"repo": REPO, "max_length": "5"},
        {"repo": REPO, "top": 0},
        {"repo": REPO, "top": import_cycles.MAX_TOP + 1},
        {"repo": REPO, "top": 2.5},
    ],
)
def test_invalid_arguments_are_tool_errors(tmp_path, arguments):
    _error(_server(tmp_path), **arguments)


def test_schema_bounds_match_the_module(tmp_path):
    schema = next(s for s in _server(tmp_path).tool_schemas() if s["name"] == "import_cycles")
    props = schema["inputSchema"]["properties"]
    assert schema["inputSchema"]["required"] == ["repo"]
    assert props["max_length"]["maximum"] == import_cycles.MAX_MAX_LENGTH
    assert props["top"]["maximum"] == import_cycles.MAX_TOP


def _pair_server(tmp_path, links, extra_nodes=()):
    nodes = [_file(REPO, "src/j.ts"), _file(REPO, "src/k.ts"), *extra_nodes]
    return _server(tmp_path, nodes, links)


def test_deferred_import_does_not_close_a_cycle(tmp_path):
    links = [_imp("src/j.ts", "src/k.ts"), _imp("src/k.ts", "src/j.ts", deferred=True)]
    payload = _call(_pair_server(tmp_path, links), repo=REPO)
    assert payload["cycles"] == []
    assert payload["degraded"] == []


@pytest.mark.parametrize("stored_reversed", [False, True])
def test_reverse_import_stamp_closes_a_cycle(tmp_path, stored_reversed):
    """One undirected edge per file pair: the other file's import back is a
    `reverse_import` stamp. The edge's own file decides orientation, whichever
    endpoint the link lists as source."""
    link = _imp("src/j.ts", "src/k.ts", reverse_import=True)
    if stored_reversed:
        link["source"], link["target"] = link["target"], link["source"]
    payload = _call(_pair_server(tmp_path, [link]), repo=REPO)
    assert _cycles(payload) == [["src/j.ts", "src/k.ts"]]


def test_self_import_is_a_length_one_cycle(tmp_path):
    symbol = make_node(REPO, "helper", "src/j.ts", node_id=f"{REPO}:src/j.ts#helper")
    links = [
        {
            **make_link(f"{REPO}:src/j.ts", symbol["id"], relation="imports_from"),
            "source_file": "src/j.ts",
        },
        _imp("src/j.ts", "src/k.ts"),
        _imp("src/k.ts", "src/j.ts"),
    ]
    server = _pair_server(tmp_path, links, extra_nodes=[symbol])
    assert _cycles(_call(server, repo=REPO, max_length=1)) == [["src/j.ts"]]
    payload = _call(server, repo=REPO)
    assert _cycles(payload) == [["src/j.ts"], ["src/j.ts", "src/k.ts"]]
    assert sorted(c["length"] for c in payload["cycles"]) == [1, 2]


def test_edges_that_cannot_close_a_cycle_are_marked(tmp_path):
    no_file = _imp("src/j.ts", "src/k.ts")
    del no_file["source_file"]
    links = [no_file, _imp("src/k.ts", "src/j.ts", type_only=True)]
    payload = _call(_pair_server(tmp_path, links), repo=REPO)
    assert payload["resolved"] is True
    assert payload["cycles"] == []
    assert payload["degraded"] == [import_cycles.MARK_NO_RUNTIME_IMPORT_EDGES]


def test_edge_without_source_file_is_ignored(tmp_path):
    no_file = _imp("src/k.ts", "src/j.ts")
    del no_file["source_file"]
    payload = _call(_pair_server(tmp_path, [_imp("src/j.ts", "src/k.ts"), no_file]), repo=REPO)
    assert payload["cycles"] == []
    assert payload["degraded"] == []


def _ring(size: int, chords_per_file: int) -> tuple[list[dict], list[dict]]:
    """One strongly connected component of `size` files: a ring plus chords."""
    rng = random.Random(7)
    names = [f"src/m{i:04d}.ts" for i in range(size)]
    nodes = [_file(REPO, name) for name in names]
    pairs = {(i, (i + 1) % size) for i in range(size)}
    while len(pairs) < size * (1 + chords_per_file):
        a, b = rng.sample(range(size), 2)
        pairs.add((a, b))
    return nodes, [_imp(names[a], names[b]) for a, b in sorted(pairs)]


def test_large_component_limits_the_search_and_returns_quickly(tmp_path):
    size = 1000
    assert size > import_cycles.MAX_SEARCH_SCC
    nodes, links = _ring(size, 2)
    server = _server(tmp_path, nodes, links)
    started = time.perf_counter()
    payload = _call(server, repo=REPO, max_length=10, top=200)
    elapsed = time.perf_counter() - started
    # Unguarded, graphify spends seconds here (800 files: 4.2 s measured).
    assert elapsed < 2.0, elapsed
    assert payload["degraded"] == [import_cycles.MARK_SEARCH_LIMITED]
    assert all(c["length"] <= import_cycles.LIMITED_MAX_LENGTH for c in payload["cycles"])
    # No marker when the caller asked for no more than the limited search.
    short = _call(server, repo=REPO, max_length=2)
    assert short["degraded"] == []


def test_small_component_is_searched_in_full(tmp_path):
    nodes, links = _ring(20, 1)
    payload = _call(_server(tmp_path, nodes, links), repo=REPO, max_length=10, top=200)
    assert import_cycles.MARK_SEARCH_LIMITED not in payload["degraded"]
    assert max(c["length"] for c in payload["cycles"]) > 2


def test_results_are_cached_per_generation(tmp_path, monkeypatch):
    calls = []
    real = import_cycles.find_import_cycles

    def counting(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(import_cycles, "find_import_cycles", counting)
    server = _server(tmp_path)
    first = _call(server, repo=REPO)
    assert _call(server, repo=REPO) == first
    assert len(calls) == 1
    assert calls[0]["top_n"] == import_cycles.DEFAULT_TOP + 1
    _call(server, repo=REPO, top=3)
    assert len(calls) == 2
    # Another generation object, even with the same generation_id, recomputes.
    _call(_server(tmp_path), repo=REPO)
    assert len(calls) == 3
