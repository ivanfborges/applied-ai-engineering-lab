"""Independent oracles and invariants for the expanded synthetic laboratory."""

from pathlib import Path
import sys
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.stats import binom
from sklearn.metrics import ndcg_score

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import from_scratch as analytical
import lab_core as core
from lab_data import make_corpus, make_queries


def test_fixture_schema_judgments_and_prespecified_split():
    docs, queries = make_corpus(), make_queries()
    assert len(docs) == 100 and len({doc['document_id'] for doc in docs}) == 100
    assert len({doc['topic'] for doc in docs}) == 10
    required = {'document_id','text','topic','jurisdiction','tenant_id','document_type','year','status'}
    assert all(required <= doc.keys() for doc in docs)
    assert len({doc['variant'] for doc in docs}) == 10
    assert sum(query['split']=='development' for query in queries) == 6
    assert sum(query['split']=='held-out' for query in queries) == 6
    assert sum(not query['qrels'] for query in queries) == 1
    assert all(set(query['qrels']) <= {doc['document_id'] for doc in docs} for query in queries)
    assert sum(core.eligible_mask(docs)) == 70
    assert make_corpus() == docs and make_queries() == queries


def test_normalization_constants_empty_and_population():
    assert_allclose(core.minmax([3,5,7]), [0,.5,1])
    assert_allclose(core.minmax([5,5]), [0,0])
    assert core.minmax([]).size == 0
    for scores in ([1,np.nan], [[1,2]]):
        with pytest.raises(ValueError): core.minmax(scores)


def test_bm25_decomposition_and_tokenizer_difference():
    docs = [doc['text'] for doc in make_corpus()]
    for query in ('ERR-417', 'appeal administrative fine', '', 'unseenword'):
        components=core.bm25_components(query,docs)
        total=np.sum(list(components.values()),axis=0) if components else np.zeros(len(docs))
        assert_allclose(total,analytical.bm25_scores(query,docs),atol=1e-12)
    assert analytical.tokenize('ERR-417')==['err','417']
    assert core.identifier_tokens('ERR-417')==['err-417']
    assert core.bm25_components('',[]) == {}


def test_factor_formula_saturation_and_length():
    f=np.array([0,1,2,20,1e6])
    assert_allclose(core.term_factor(f,1,1.5,.75), f*2.5/(f+1.5))
    assert core.term_factor(1e6,1,1.5,.75)<2.5
    assert core.term_factor(2,2,1.5,.75)<core.term_factor(2,1,1.5,.75)
    assert_allclose(core.term_factor(2,[1,2,3],1.5,0),np.repeat(5/3.5,3))


@pytest.mark.parametrize('args', [(-1,1), (1,0), (1,1,0,.5), (1,1,1.5,1.1)])
def test_factor_rejects_invalid_inputs(args):
    with pytest.raises(ValueError): core.term_factor(*args)


@pytest.mark.parametrize('strategy',core.STRATEGIES)
def test_all_strategies_enforce_final_eligibility(strategy):
    docs,query=make_corpus(),make_queries()[0]
    dense=np.array([2 if d['tenant_id']=='beta' else 1 for d in docs],float)
    result=core.retrieve(docs,query,dense,strategy)
    assert set(result['ranking'])<=set(result['eligible'])
    assert set(result['candidates'])<=set(result['eligible'])
    assert len(result['candidates'])==len(set(result['candidates']))


def test_prefilter_postfilter_and_identical_normalization_population():
    docs=make_corpus();q=make_queries()[0];dense=np.arange(100,dtype=float)
    settings=core.Settings(top_k=5,candidate_k=1)
    pre=core.retrieve(docs,q,dense,'hybrid-pre',settings)
    post=core.retrieve(docs,q,dense,'hybrid-post',settings)
    assert_allclose(pre['normalized_dense'],post['normalized_dense'])
    assert_allclose(pre['normalized_sparse'],post['normalized_sparse'])
    assert len(post['ranking'])<len(pre['ranking'])
    empty=core.retrieve(docs,q,dense,'rrf',filters={'tenant_id':'nonexistent'})
    assert empty['ranking']==[] and empty['metrics']['recall_at_k'] is None
    assert core.retrieve([],q,[],'rrf')['ranking']==[]
    with pytest.raises(ValueError):core.eligible_mask(docs,{'year_min':2025,'year_max':2020})


def test_query_constraint_overrides_ui_and_ties():
    docs=make_corpus();q=make_queries()[5]
    result=core.retrieve(docs,q,np.ones(100),'dense',filters={'document_type':'manual'})
    assert all(d['document_type']=='policy' for d in docs if d['document_id'] in result['ranking'])
    assert result['ranking']==sorted(result['ranking'])


def test_graded_metrics_independent_sklearn_oracle():
    qrels={'a':2,'b':1,'c':0};ranking=['b','c','a'];universe=set(qrels)
    metrics=core.graded_metrics(ranking,qrels,universe,ranking,3)
    expected=ndcg_score([[3,1,0]],[[1,3,2]],k=3)
    assert_allclose(metrics['ndcg_at_k'],expected)
    assert metrics['recall_at_k']==1 and metrics['rr_at_k']==1
    assert metrics['precision_at_k']==2/3 and metrics['candidate_coverage']==1
    unsupported=core.graded_metrics(['a'],{},universe,['a'],5)
    assert unsupported['recall_at_k'] is None and unsupported['ndcg_at_k'] is None
    assert unsupported['precision_at_k']==0 and unsupported['returned']==1


def test_binomial_mc_and_correlated_model():
    rows=core.starvation(seed=83,trials=15000,k=5,budgets=(20,40),probabilities=(.25,))
    assert rows==core.starvation(seed=83,trials=15000,k=5,budgets=(20,40),probabilities=(.25,))
    for row in rows:
        assert_allclose(row['theory_success'],binom.sf(4,row['budget'],.25))
        assert abs(row['observed_mean']-row['expected'])<.1
        assert abs(row['observed_success']-row['theory_success'])<5*row['mc_se']+.001
        assert row['correlated_mean']<row['observed_mean']
    with pytest.raises(ValueError):core.starvation(budgets=(101,))


@pytest.mark.parametrize('settings',[core.Settings(top_k=0),core.Settings(candidate_k=0),core.Settings(alpha=2),core.Settings(c=0)])
def test_invalid_configuration(settings):
    with pytest.raises(ValueError):core.retrieve(make_corpus(),make_queries()[0],np.zeros(100),'rrf',settings)
