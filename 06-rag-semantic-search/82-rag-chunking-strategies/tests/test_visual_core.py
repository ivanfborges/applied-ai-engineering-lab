"""Independent numerical, source-position and eligibility contracts for the visual lab."""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chunking_lab as core


@pytest.fixture(scope="module")
def lab():
    return core.Laboratory()


def test_short_document_defaults_and_empty_splitter_contract():
    doc=core.LabDocument("d","synthetic://d","v2","alpha beta gamma")
    for strategy in core.STRATEGIES:
        representation=core.Representation([doc])
        chunks,parents,trace=core.chunk_documents([doc],strategy,8,representation=representation)
        assert len(chunks)==1
        assert chunks[0].text==doc.text
        empty=replace(doc,text="")
        assert core.chunk_documents([empty],strategy,8,representation=representation)==([],{},[])


@pytest.mark.parametrize("strategy",core.STRATEGIES)
def test_every_strategy_preserves_coverage_offsets_headings_and_caps(lab,strategy):
    overlap=8 if strategy in ("overlap","parent-child") else 0
    chunks,parents,trace=core.chunk_documents(lab.documents,strategy,32,overlap,lab.representation,parent_size=96)
    assert len({c.chunk_id for c in chunks})==len(chunks)
    for doc in lab.documents:
        local=[c for c in chunks if c.document_id==doc.document_id]
        assert core.position_set(local)=={(doc.document_id,doc.version,i) for i in range(len(doc.text.split()))}
        for c in local:
            assert c.text==" ".join(doc.text.split()[c.start:c.end])
            assert 0<c.end-c.start<=32
            assert c.section_heading
            assert c.version==doc.version and c.source==doc.source
            assert dict(c.metadata)["access_group"]==doc.access_group
            if c.parent_id:
                p=parents[c.parent_id]
                assert p.start<=c.start<c.end<=p.end
                assert p.end-p.start<=96
    if strategy=="recursive":
        assert any(t["decision"]=="split" for t in trace)


@pytest.mark.parametrize("kwargs",[
    dict(size=0),dict(size=4,overlap=4),dict(size=4,overlap=-1),
    dict(size=True),dict(strategy="unknown"),dict(strategy="fixed",overlap=1),
    dict(strategy="structure",overlap=1),dict(strategy="parent-child",size=64,parent_size=32),
])
def test_invalid_splitter_inputs(lab,kwargs):
    with pytest.raises(ValueError):
        core.chunk_documents(lab.documents,**kwargs)


def test_recursive_keeps_a_small_section_and_descends_oversized_units():
    doc=core.LabDocument("d","synthetic://d","v2","# Short\n\nA rule.\n\n# Long\n\n"+" ".join(["oversized"]*50))
    ranges,trace=core.recursive_ranges(doc,8)
    assert ranges[0]==(0,4,"section")
    assert {i for a,b,_ in ranges for i in range(a,b)}==set(range(len(doc.text.split())))
    assert all(b-a<=8 for a,b,_ in ranges)
    assert any(reason=="word cap" for _,_,reason in ranges)


@pytest.mark.parametrize("mode,value",[("fixed",.4),("fixed",1.0),("percentile",75),("percentile",100)])
def test_semantic_windows_are_actual_vector_distances_and_bounded(lab,mode,value):
    doc=lab.documents[0]
    ranges,info=core.semantic_ranges(doc,lab.representation,32,10,value,mode,2)
    assert all(0<b-a<=32 for a,b,_ in ranges)
    assert {i for a,b,_ in ranges for i in range(a,b)}==set(range(len(doc.text.split())))
    sentences=core.sentence_ranges(doc.text);words=doc.text.split()
    texts=[" ".join(words[sentences[max(0,i-1)][0]:sentences[min(len(sentences)-1,i+1)][1]]) for i in range(len(sentences))]
    vectors=lab.representation.encode(texts)
    oracle=1-np.diag(cosine_similarity(vectors[:-1],vectors[1:]))
    assert_allclose(info["distances"],oracle,atol=1e-14)
    assert_allclose(info["similarities"],1-oracle,atol=1e-14)
    if mode=="percentile":assert_allclose(info["threshold"],np.percentile(oracle,value),atol=1e-14)
    assert any(reason=="max size" for _,_,reason in ranges)


@pytest.mark.parametrize("kwargs",[dict(threshold=np.nan),dict(threshold=-1),dict(threshold=101,threshold_mode="percentile"),
                                     dict(window=0),dict(minimum=65),dict(threshold_mode="unknown")])
def test_invalid_semantic_inputs(lab,kwargs):
    with pytest.raises(ValueError):
        core.semantic_ranges(lab.documents[0],lab.representation,**kwargs)


def test_frozen_idf_scores_and_enrichment_are_separate_from_filtering(lab):
    before=lab.representation.vectorizer.idf_.copy()
    chunks,_,_=core.chunk_documents(lab.documents,"fixed",32)
    filters={"version":"v2","access_group":"public","department":"legal"}
    hits,scores,count=core.retrieve(chunks,lab.queries[2].text,lab.representation,5,filters)
    candidates=[c for c in chunks if core.eligible(c,filters)]
    assert count==len(candidates)
    oracle=cosine_similarity(lab.representation.encode([c.text for c in candidates]),lab.representation.encode([lab.queries[2].text])).ravel()
    expected=sorted(range(len(candidates)),key=lambda i:(-oracle[i],candidates[i].chunk_id))[:5]
    assert hits==[candidates[i] for i in expected]
    assert_allclose(scores,oracle[expected],atol=1e-14)
    enriched,_,enriched_count=core.retrieve(chunks,lab.queries[2].text,lab.representation,5,filters,True)
    assert enriched_count==count
    assert all(core.eligible(c,filters) for c in enriched)
    assert core.embedding_text(chunks[0],True).endswith(chunks[0].text)
    assert_allclose(before,lab.representation.vectorizer.idf_,rtol=0,atol=0)


def test_expansion_cannot_cross_authorization_or_version(lab):
    filters={"access_group":"public","version":"v2"}
    r=lab.evaluate("parent-child",size=8,parent_size=96,top_k=12,filters=filters)
    assert len(r["candidates"])>len(r["unique"])
    assert all(core.eligible(c,filters) for c in r["selected"])
    child=r["hits"][0];parents=r["parents"].copy()
    parent=parents[child.parent_id]
    parents[child.parent_id]=replace(parent,metadata=tuple((k,"restricted" if k=="access_group" else v) for k,v in parent.metadata))
    with pytest.raises(ValueError,match="eligibility"):
        core.expand_parents([child],parents,filters)
    with pytest.raises(ValueError,match="provenance"):
        core.expand_parents([replace(child,version="v1")],r["parents"],filters)
    with pytest.raises(ValueError,match="missing"):
        core.expand_parents([replace(child,parent_id="unknown")],r["parents"],filters)


def test_budget_and_position_metrics_never_double_count(lab):
    r=lab.evaluate("overlap",size=16,overlap=12,top_k=8,budget=48)
    m=r["metrics"]
    assert m["body_words"]<=48
    assert 0<=m["evidence_recall"]<=1 and 0<=m["context_precision"]<=1
    a=core.make_chunk(lab.documents[0],0,16)
    b=core.make_chunk(lab.documents[0],4,20)
    assert core.coverage([a,b],r["gold"])["repeated_words"]==12
    doubled=core.coverage(r["selected"]*2,r["gold"])
    assert doubled["evidence_recall"]==m["evidence_recall"]
    assert doubled["context_precision"]==m["context_precision"]
    assert doubled["body_words"]==2*m["body_words"]
    unsupported=lab.evaluate(query=lab.queries[-1])
    assert unsupported["metrics"]["evidence_recall"] is None
    assert unsupported["hits"]


def test_index_amplification_matches_exact_finite_arithmetic():
    for length in (0,1,31,32,33,300,1600):
        for size in (8,32,128):
            for overlap in (0,size//4,size-1):
                row=core.amplification(length,size,overlap)
                expected_n=max(1,1+int(np.ceil((length-size)/(size-overlap)))) if length else 0
                assert row["chunks"]==expected_n
                assert row["indexed_words"]==(length+(expected_n-1)*overlap if length else 0)
                assert row["estimated_raw_vector_bytes"]==expected_n*384*4
                assert row["measured_amplification"] is None if not length else row["measured_amplification"]>=1
    assert core.amplification(1600,400,100)["measured_amplification"]==1.25


def test_pareto_dominance_duplicate_points_and_minimized_cost():
    frame=pd.DataFrame(dict(mean_evidence_recall=[1,1,.5,1],mean_context_precision=[.5,.5,.5,.4],index_amplification=[1,1,2,1]))
    assert core.pareto_mask(frame).tolist()==[True,True,False,False]


def test_shared_projection_preserves_one_fitted_coordinate_system(lab):
    vectors=lab.representation.encode([d.text for d in lab.documents]+[q.text for q in lab.queries])
    coordinates,variance=core.projection(vectors)
    assert coordinates.shape==(len(vectors),3)
    assert 0<sum(variance)<=1
    # Repeated source text has the same position in the one fitted projection.
    repeated=np.vstack([vectors,vectors[0]])
    repeated_coordinates,_=core.projection(repeated)
    assert_allclose(repeated_coordinates[0],repeated_coordinates[-1],atol=1e-14)
    assert np.isfinite(coordinates).all()


def test_experiment_rows_are_reproducible_measurements(lab):
    frame,details=core.experiments(lab)
    assert len(frame)==29 and len(details)==250
    assert frame.iloc[:25]["size"].value_counts().to_dict()=={16:5,32:5,64:5,128:5,256:5}
    assert frame["mean_evidence_recall"].between(0,1).all()
    assert frame["mean_context_precision"].between(0,1).all()
    assert frame.mean_context_words.max()<=160
    assert frame.duplicate_context_ratio.between(0,1).all()
    row,_=core.summary_row(lab,dict(strategy="overlap",size=32,overlap=16))
    measured=frame[(frame["size"]==32)&(frame.overlap==16)].iloc[0]
    for field in ("mean_evidence_recall","mean_context_precision","index_chunks","indexed_words"):
        assert measured[field]==row[field]


def test_dense_snapshot_requests_only_required_files_and_never_downloads(lab,monkeypatch,tmp_path):
    calls=[]
    def offline_snapshot(*args,**kwargs):
        calls.append(kwargs)
        raise OSError("offline cache sentinel")
    monkeypatch.setitem(sys.modules,"huggingface_hub",SimpleNamespace(snapshot_download=offline_snapshot))
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace())
    monkeypatch.setitem(sys.modules,"sentence_transformers",SimpleNamespace(SentenceTransformer=object))
    with pytest.raises(RuntimeError,match="Pinned dense model missing"):
        core.Representation(lab.documents,"dense",tmp_path)
    assert calls[0]["local_files_only"] is True
    assert set(calls[0]["allow_patterns"])==set(core.MODEL_FILES)
    assert "model.safetensors" in calls[0]["allow_patterns"]
    assert calls[0]["revision"]==core.MODEL_REVISION
    assert calls[0]["token"] is False
