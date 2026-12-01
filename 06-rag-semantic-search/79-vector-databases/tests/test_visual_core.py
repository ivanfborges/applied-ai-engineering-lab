"""Numerical invariants for educational traces, PQ and retrieval architecture."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from threadpoolctl import threadpool_limits


TOPIC=Path(__file__).resolve().parents[1]
for name in ("from_scratch", "visual_core", "example", "experiments"):
    spec=importlib.util.spec_from_file_location(name,TOPIC/f"{name}.py")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
core=sys.modules["visual_core"]
reference=sys.modules["from_scratch"]
experiments=sys.modules["experiments"]


@pytest.fixture(autouse=True)
def limit_threads():
    with threadpool_limits(limits=1):
        yield


def test_deterministic_groups_and_metric_counterexample():
    x, labels, centers=core.semantic_space(50,79)
    assert_array_equal(x,core.semantic_space(50,79)[0])
    assert len(np.unique(labels))==5
    candidates=[[3,.1],[.6,0],[1,.5]]
    raw=[core.metric_ranking(candidates,[1,0],3,m)[0].tolist() for m in ("cosine","dot","euclidean")]
    assert len({tuple(ids) for ids in raw})>1
    normalized=[core.metric_ranking(candidates,[1,0],3,m,True)[0] for m in ("cosine","dot","euclidean")]
    assert_array_equal(normalized[0],normalized[1])
    assert_array_equal(normalized[0],normalized[2])
    assert_allclose(core.metric_ranking(candidates,[1,0],3,"cosine")[1],
                    core.metric_ranking(np.array(candidates)*5,[7,0],3,"cosine")[1])


def test_metric_animation_changes_length_and_reaches_unit_identity():
    states=core.metric_trace(8)
    assert len(states)==24
    radial=[s for s in states if s["phase"]=="normalization"]
    assert radial[0]["magnitude"]==2 and radial[-1]["magnitude"]==1
    assert_allclose([s["cosine"] for s in radial],.5)
    for state in states:
        assert_allclose(np.linalg.norm(state["vector"]),state["magnitude"])
        assert_allclose(state["dot"],state["vector"][0])
    final=radial[-1]
    assert_allclose(final["distance"]**2,2-2*final["cosine"])
    with pytest.raises(ValueError):core.metric_trace(1)


def test_exact_trace_counts_ties_and_final_oracle():
    x=np.array([[1,0],[-1,0],[0,2],[0,.1]])
    frames=core.exact_trace(x,[0,0],2)
    assert [f["calculations"] for f in frames]==list(range(5))
    assert frames[2]["ids"]==[0,1]
    assert frames[-1]["ids"]==reference.exact_l2(x,[[0,0]],2)[1][0].tolist()


def test_hierarchical_graph_trace_has_real_edges_counts_and_valid_results():
    x=core.semantic_space(36,79)[0][:,:2]
    for ef in (3,12):
        run=core.graph_trace(x,[2.4,2.5],3,ef)
        assert len(run["ids"])==3 and len(set(run["ids"]))==3
        assert set(run["ids"])<=set(range(len(x)))
        counts=[f["calculations"] for f in run["frames"]]
        assert counts==sorted(counts) and max(counts)<=len(x)
        assert {f["layer"] for f in run["frames"]}=={0,1,2}
        assert all(len(f["candidates"])<=ef for f in run["frames"] if f["layer"]==0)
        assert all(b in run["layers"][f["layer"]][a] for f in run["frames"] for a,b in f["edges"])
        for graph in run["layers"]:
            for i,neighbors in graph.items():
                assert all(i in graph[j] for j in neighbors)
    with pytest.raises(ValueError):
        core.graph_trace(x,[0,0],k=5,ef=2)


def test_ivf_full_probe_and_deliberate_boundary_miss():
    x=core.semantic_space(60,79)[0][:,:2]
    model=core.lloyd_trace(x,4)
    result=core.ivf_probe(model,[1.1,.7],5,4)
    assert result["recall"]==1 and result["vector_calculations"]==len(x)
    assert_array_equal(result["ids"],reference.exact_l2(x,[[1.1,.7]],5)[1][0])
    fixture,q=core.boundary_fixture()
    assert core.ivf_probe(fixture,q,1,1)["recall"]==0
    assert core.ivf_probe(fixture,q,1,2)["recall"]==1
    for bad in (0,5):
        with pytest.raises(ValueError):
            core.ivf_probe(model,[1,1],5,bad)


@pytest.mark.parametrize("m,words",[(2,4),(4,8)])
def test_pq_codes_reconstruction_error_and_adc_oracle(m,words):
    rng=np.random.default_rng(79)
    training,vectors,queries=rng.normal(size=(3,120,8))
    books=core.fit_pq(training,m,words)
    codes=core.pq_encode(vectors,books)
    assert codes.shape==(120,m) and codes.max()<words and codes.min()>=0
    reconstruction=core.pq_decode(codes,books)
    for item in range(10):
        expected=np.concatenate([books[j,codes[item,j]] for j in range(m)])
        assert_allclose(reconstruction[item],expected)
    distances,tables=core.adc_distances(queries[0],codes,books)
    assert_allclose(distances,np.sum((reconstruction-queries[0])**2,axis=1),atol=1e-12)
    assert len(tables)==m
    assert_allclose(books,core.fit_pq(training,m,words))
    bad=codes.astype(int);bad[0,0]=words
    with pytest.raises(ValueError):core.pq_decode(bad,books)


@pytest.mark.parametrize("m,words",[(3,4),(2,0),(2,1000)])
def test_invalid_pq_configs(m,words):
    with pytest.raises(ValueError):core.fit_pq(np.ones((20,8)),m,words)


def test_storage_units_codebooks_replicas_and_padding():
    assert core.storage_bytes(1_000_000,768)["payload"]==3_072_000_000
    result=core.storage_bytes(10,8,"pq",replicas=2,subvectors=2,codewords=8,
                              graph_bytes_per_vector=12,metadata_bytes_per_vector=4)
    assert result["payload"]==10 # two 3-bit IDs, rounded to one byte per vector
    assert result["codebooks"]==8*8*4
    assert result["replicated_total"]==2*(10+256+160)
    for kwargs in ({"precision":"unknown"},{"replicas":0},{"graph_bytes_per_vector":-1},
                   {"precision":"pq","subvectors":3}):
        with pytest.raises(ValueError):core.storage_bytes(10,8,**kwargs)


def test_filter_all_metadata_fields_shortfalls_empty_and_no_unauthorized_results():
    x=np.column_stack((np.arange(8),np.zeros(8)))
    metadata=[{"tenant":"A" if i>=4 else "B","category":"legal" if i%2==0 else "finance",
               "version":2 if i!=6 else 1,"access":1 if i!=7 else 3} for i in range(8)]
    result=core.filtered_search(x,[0,0],metadata,category="legal",k=3,budget=3)
    assert_array_equal(result["truth"],[4,-1,-1])
    assert_array_equal(result["post"],[-1,-1,-1])
    assert result["recall"]==0
    full=core.filtered_search(x,[0,0],metadata,category="legal",k=3,budget=20)
    assert full["recall"]==1 and all(result["eligible"][i] for i in full["post"] if i>=0)
    assert core.filtered_search(x,[0,0],metadata,tenant="missing")["recall"] is None


def test_rrf_exact_arithmetic_missing_items_ties_and_rejection():
    order,parts=core.rrf([[0,1],[1,2]],constant=1)
    assert order==[1,0,2]
    assert_allclose(parts[1],[1/3,1/2])
    assert parts[0][1]==0
    assert core.rrf([[2],[1]],1)[0]==[1,2]
    for rankings,constant in (([[1,1]],60),([[1]],0),([[1]],np.nan)):
        with pytest.raises(ValueError):core.rrf(rankings,constant)


def test_rank_transition_is_continuous_at_dense_midpoint():
    lexical,dense,fused=[0,1],[1,2],[1,0,2]
    middle=core.rank_positions(lexical,dense,fused,.5)
    before=core.rank_positions(lexical,dense,fused,.5-1e-8)
    after=core.rank_positions(lexical,dense,fused,.5+1e-8)
    assert middle[1]==1 and middle[2]==2
    for item in fused:
        assert abs(before[item]-after[item])<1e-6
    assert core.rank_positions(lexical,dense,fused,1)=={1:1,0:2,2:3}


def test_architecture_policy_dedup_rerank_budget_and_citations():
    record=core.context_pipeline(90)
    assert all(r["tenant"]=="A" for stage in ("eligible","deduplicated","reranked","context") for r in record[stage])
    unique=record["deduplicated"]
    assert len({r["fingerprint"] for r in unique})==len(unique)
    assert record["tokens"]==sum(r["tokens"] for r in record["context"])<=90
    assert all(r["source"].startswith("DOC") for r in record["context"])
    assert core.context_pipeline(1)["context"]==[]
    assert record["reranked"]!=record["deduplicated"]


def test_query_animation_records_follow_gates_reranking_and_budget():
    states=core.retrieval_states(90)
    assert len(states)==11
    by_stage={s["stage"]:s for s in states}
    assert by_stage["Access gate"]["removed"]==["C0","C6"]
    assert by_stage["Deduplicate"]["removed"]==["C3"]
    for state in states[6:]:
        assert all(r["tenant"]=="A" for r in state["records"])
    assert [r["id"] for r in states[7]["records"]]!=[r["id"] for r in states[8]["records"]]
    assert states[-1]["records"]==core.context_pipeline(90)["context"]
    assert states[-1]["token_units"]==68 and states[-1]["token_units"]<=90
    assert core.retrieval_states(1)[-1]["records"]==[]


def test_benchmark_samples_independent_reproducible_and_frontier_grouped():
    a=experiments.samples(600,16,24,"gaussian")
    b=experiments.samples(600,16,24,"gaussian")
    for first,second in zip(a,b):assert_array_equal(first,second)
    assert not np.array_equal(a[0][:24],a[1][:24])
    assert not np.array_equal(a[1][:24],a[2])
    rows=[{"distribution":"gaussian","n":100,"dimension":8,"recall":r,"p95_ms":t} for r,t in ((.8,1),(.7,2),(.9,3))]
    rows.append({"distribution":"clustered","n":100,"dimension":8,"recall":.1,"p95_ms":9})
    assert experiments.pareto_indices(rows)==[0,2,3]


def test_dimensions_original_space_and_distance_cv():
    rows=core.dimensional_samples()
    assert [r["dimension"] for r in rows]==[2,8,32,128,384,768,1536]
    for row in rows:
        assert_allclose(row["distance_cv"],row["distances"].std()/row["distances"].mean())
        assert row["nearest"]<=row["farthest"] and len(row["cosine"])==256
    assert rows[-1]["distance_cv"]<rows[0]["distance_cv"]
