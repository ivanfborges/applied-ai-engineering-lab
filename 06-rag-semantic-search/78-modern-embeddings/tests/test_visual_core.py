"""Meaningful contracts for visual calculations, real pooling and query projection."""

from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from sklearn.decomposition import PCA

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
import visual_core as core
from from_scratch import normalize_rows, pairwise_scores
from visual_data import CORPUS, JUDGED_QUERIES


@pytest.mark.parametrize("angle,expected", [(0,1),(90,0),(180,-1)])
def test_analytical_geometry(angle,expected):
    for magnitude in (.1,1,3):
        row=core.geometry(angle,magnitude)
        assert row["cosine"] == pytest.approx(expected,abs=1e-15)
        assert row["dot"] == pytest.approx(magnitude*expected,abs=1e-15)
        assert row["euclidean"] == pytest.approx(np.linalg.norm(np.array([1,0])-row["b"]))


@pytest.mark.parametrize("angle,magnitude", [(-1,1),(181,1),(np.nan,1),(1,0),(1,-1),(1,np.inf)])
def test_invalid_geometry(angle,magnitude):
    with pytest.raises(ValueError):core.geometry(angle,magnitude)


def test_radial_interpolation_preserves_all_cosines():
    values=np.array([[2,.1,0],[-.3,2,1],[0,0,.2]])
    original=pairwise_scores(values,values)
    for alpha in np.linspace(0,1,7):
        current=core.radial_interpolation(values,float(alpha))
        assert_allclose(pairwise_scores(current,current),original,atol=1e-14)
    assert_allclose(np.linalg.norm(core.radial_interpolation(values,1),axis=1),1)
    for bad in ([[0,0]],[[np.nan,1]]):
        with pytest.raises(ValueError):core.radial_interpolation(bad,.5)
    with pytest.raises(ValueError):core.radial_interpolation(values,1.1)


def test_random_direction_statistics_match_theory_and_common_bins():
    experiment=core.concentration(78,3000)
    bins=experiment["bins"]
    for row in experiment["rows"]:
        d=row["dimension"]
        assert row["theoretical_std"]==pytest.approx(1/np.sqrt(d))
        assert abs(row["mean"])<4/np.sqrt(d*3000)
        assert row["std"]==pytest.approx(1/np.sqrt(d),rel=.09)
        assert np.sum(row["density"]*np.diff(bins))==pytest.approx(1)


def test_neighbor_exclusion_total_occurrences_and_shift():
    vectors=np.eye(6)
    stats=core.neighborhood_statistics(vectors,2)
    assert stats["counts"].sum()==12
    assert all(i not in neighbors for i,neighbors in enumerate(stats["neighbors"]))
    experiment=core.anisotropy(78,80,32,5)
    assert experiment["shared_direction"]["mean_pairwise_cosine"]>experiment["isotropic"]["mean_pairwise_cosine"]+.5
    for name in ["isotropic","shared_direction"]:
        assert experiment[name]["counts"].sum()==80*5
    with pytest.raises(ValueError):core.neighborhood_statistics(vectors,6)


@pytest.mark.integration
def test_real_sgd_matched_initialization_and_reproducibility():
    result=core.contrastive_training(78,40)
    repeat=core.contrastive_training(78,40)
    for run,other in zip(result["runs"],repeat["runs"]):
        assert_allclose(run["states"][0],result["initial"],atol=1e-14)
        assert_allclose(run["states"],other["states"],atol=0)
        assert_allclose(np.linalg.norm(run["states"],axis=2),1,atol=1e-14)
        assert run["loss"][-1]<run["loss"][0]
        assert not np.array_equal(run["states"][0],run["states"][-1])
        assert np.isfinite(run["loss"]).all()
    with pytest.raises(ValueError):core.contrastive_training(78,3,[0])


def test_relevance_denominators_and_rank_fusion():
    metrics=core.precision_recall(["a","x","b","c"],["a","b","c"],2)
    assert metrics=={"precision":.5,"recall":1/3,"hits":1}
    order=core.rrf([0,1,2],[2,1,0])
    assert sorted(order)==[0,1,2]
    assert core.rrf([0,1,2],[0,1,2]).tolist()==[0,1,2]
    with pytest.raises(ValueError):core.rrf([0,1],[0,0])
    with pytest.raises(ValueError):core.precision_recall(["a","a"],["a"],2)
    assert len(CORPUS)==48
    for query in JUDGED_QUERIES:
        assert set(query["relevant"])<={row["id"] for row in CORPUS}


def test_retrieval_uses_original_space_and_frozen_document_pca():
    rng=np.random.default_rng(78)
    vectors=normalize_rows(rng.normal(size=(48,6)))
    query=vectors[:1]
    pca=PCA(n_components=3).fit(vectors)
    before=pca.components_.copy()
    result=core.search(vectors,query,pca,k=3)
    assert result["indices"][0]==0
    assert_allclose(result["query_coordinates"],pca.transform(query)[0])
    assert_allclose(pca.components_,before,atol=0)
    filtered=core.search(vectors,query,pca,k=48,category="Cooking",threshold=-1)
    assert len(filtered["indices"])==6
    assert all(CORPUS[i]["category"]=="Cooking" for i in filtered["indices"])
    with pytest.raises(ValueError):core.search(vectors,query,pca,threshold=1.1)


@pytest.mark.integration
def test_actual_masked_pooling_and_model_module_equivalence():
    encoder=core.load_encoder()
    data=core.pooling_experiment(encoder)
    assert data["hidden"].shape[:2]==data["mask"].shape
    assert data["hidden"].shape[-1]==384
    assert not np.array_equal(data["hidden"],data["lookup"])
    assert np.sum(data["mask"][0]==0)>0
    assert data["max_absolute_error"]<2e-6
    assert np.linalg.norm(data["pooled"][0]-data["unmasked"][0])>1e-4
    assert_allclose(np.linalg.norm(data["normalized"],axis=1),1,atol=1e-14)
