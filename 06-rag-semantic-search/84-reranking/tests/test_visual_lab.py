"""Numerical contracts, controlled comparisons and actual model attention."""

from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from sklearn.metrics import ndcg_score

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
import lab_core as core
from from_scratch import maximal_marginal_relevance, minmax_scores
from lab_data import fixture


@pytest.fixture(scope="module")
def synthetic():
    return core.prepare_data()[0]


def test_fixture_determinism_labels_and_no_implicit_neural_import(monkeypatch):
    import builtins
    original=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name.split('.')[0] in ('torch','transformers','sentence_transformers'):
            raise AssertionError('synthetic mode must not import neural libraries')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    first,backend=core.prepare_data(seed=84)
    second,_=core.prepare_data(seed=84)
    assert backend is None
    assert len(first['documents'])==60 and len(first['queries'])==4
    assert len({d['id'] for d in first['documents']})==60
    assert_allclose(first['scores'],second['scores'])
    assert_allclose(np.linalg.norm(first['vectors'],axis=1),1)
    assert np.isfinite(first['scores']).all()
    assert set(first['grades'].ravel())=={0,1,2,3}
    assert 'SYNTHETIC' in first['attentions'][0]['kind']


@pytest.mark.parametrize('weight',[0,.25,.5,.75,1])
def test_trace_agrees_with_existing_mmr_and_never_repeats(synthetic,weight):
    ids=np.arange(12)
    relevance=minmax_scores(synthetic['scores'][0,ids])
    selected,trace=core.mmr_trace(relevance,synthetic['vectors'][ids],5,weight)
    assert selected==maximal_marginal_relevance(relevance,synthetic['vectors'][ids],5,weight)
    assert len(set(selected))==5
    assert trace[0]['chosen']==int(np.argmax(relevance))
    for step,row in enumerate(trace):
        assert row['selected']==selected[:step]
        if step:
            assert row['objective'][row['chosen']]==pytest.approx(max(v for i,v in enumerate(row['objective']) if i not in row['selected']))


def test_lambda_one_relevance_order_and_fixed_candidate_ceiling(synthetic):
    for qi in range(4):
        for depth in (3,5,10,20,50):
            candidates,selected=core.ranking(synthetic,qi,depth,3,1,'cross_encoder_mmr')
            _,reranked=core.ranking(synthetic,qi,depth,3,1,'cross_encoder')
            assert list(selected)==list(reranked)
            assert set(selected)<=set(candidates)
    table=core.candidate_analysis(synthetic,3)
    assert len(table)==20
    assert (table['after']<=table['candidate_recall']+1e-12).all()
    assert (table['after']<=table['oracle']+1e-12).all()
    assert (table['oracle']<=table['candidate_recall']+1e-12).all()
    for _,query in table.groupby('query'):
        assert np.all(np.diff(query['candidate_recall'])>=0)


def test_metrics_library_agreement_full_universe_and_aggregate(synthetic):
    selected=np.array([2,0,5])
    result=core.metrics(synthetic,0,selected,3)
    prediction=np.arange(60,dtype=float)*-1e-6
    prediction[selected]=[3,2,1]
    gains=2.0**synthetic['grades'][0]-1
    assert result['ndcg']==pytest.approx(ndcg_score(gains[None],prediction[None],k=3))
    assert result['precision']==pytest.approx(1/3)
    assert result['rr']==.5
    table=core.metric_table(synthetic,10,3,.5)
    assert len(table)==16
    assert table.groupby('method')['query'].nunique().tolist()==[4,4,4,4]


def test_compression_provenance_budget_source_order_and_actual_loss(synthetic):
    docs={d['id']:d['text'] for d in synthetic['documents']}
    losses=[]
    for budget in (0,10,20,30,60,120):
        for preserve in (False,True):
            result=core.compress(synthetic,0,[0,3,6],budget,preserve)
            assert result['compressed_size']<=budget
            assert result['compressed_size']==sum(s['cost'] for s in result['spans'])
            for span in result['spans']:
                assert span['text']==docs[span['doc_id']][span['start']:span['end']]
            for doc in {s['doc_id'] for s in result['spans']}:
                offsets=[s['start'] for s in result['spans'] if s['doc_id']==doc]
                assert offsets==sorted(offsets)
            losses.append(result['lost_evidence'])
    assert max(losses)>0
    full=core.compress(synthetic,0,[0,3,6],500,True)
    assert full['evidence_retention']==1
    assert core.whole_context(synthetic,0,[0,3,6],0)['spans']==[]


def test_pairwise_loss_extreme_values_and_pareto_dominance():
    assert_allclose(core.pairwise_loss([-1000,0,1000]),[1000,np.log(2),0])
    assert_allclose(core.pareto_mask([1,2,3,4],[.5,.4,.8,.7]),[True,False,True,False])
    with pytest.raises(ValueError):core.pairwise_loss([np.nan])
    with pytest.raises(ValueError):core.pareto_mask([1],[np.nan])
    with pytest.raises(ValueError):core.pareto_mask([-1],[.5])


@pytest.mark.parametrize('kwargs',[{'depth':0},{'depth':61},{'k':11},{'weight':-1},{'method':'unknown'}])
def test_invalid_ranking_configuration(synthetic,kwargs):
    config={'qi':0,'depth':10,'k':3,'weight':.5,'method':'retrieval',**kwargs}
    with pytest.raises(ValueError):core.ranking(synthetic,**config)


@pytest.mark.integration
def test_real_eager_attention_is_finite_and_not_schematic():
    backend=core.NeuralBackend('cpu',dense=True)
    vectors=backend.encoder.encode(['An appeal deadline.'],normalize_embeddings=True,show_progress_bar=False)
    assert vectors.shape==(1,384)
    assert_allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-6)
    attn=backend.attention('When is an appeal due?','An administrative appeal must be filed within 20 days.')
    assert attn['kind']=='real eager self-attention'
    assert attn['q_to_d'].shape[:2]==(6,12)
    assert attn['row_sum_max_error']<1e-5
    assert np.isfinite(attn['q_to_d']).all() and np.all(attn['q_to_d']>=0)
    scores=backend.score('What is the capital of France?',['Paris is the capital of France.','Bananas are yellow.'])
    assert scores[0]>scores[1]
