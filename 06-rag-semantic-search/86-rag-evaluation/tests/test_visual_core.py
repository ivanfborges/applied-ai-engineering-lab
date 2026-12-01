"""First-principles oracles, template integrity and Python/browser parity."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import visual_core as core


@pytest.fixture(scope="module")
def data():
    return core.build_data()


@pytest.mark.parametrize("angle,expected", [(0,1),(90,0),(180,-1)])
def test_known_geometry(angle, expected):
    values = core.geometry(angle, 5)
    assert values["mean"] == pytest.approx(expected, abs=1e-14)
    for vector in values["vectors"]:
        assert core.cosine([1,0,0], vector) == pytest.approx(expected, abs=1e-14)
        assert np.linalg.norm(vector) == pytest.approx(1)
    assert core.cosine([0,0,0], [1,0,0]) is None


@pytest.mark.parametrize("angle,count", [(-1,3),(181,3),(30,0),(30,9),(float('nan'),3),(30,1.5)])
def test_geometry_invalid(angle,count):
    with pytest.raises(ValueError):
        core.geometry(angle,count)


def test_faithfulness_and_completeness_controls():
    scores = [core.composition(2,0,u)["faithfulness"] for u in range(8)]
    assert scores == sorted(scores, reverse=True)
    assert core.composition(1)["faithfulness"] == 1
    assert core.composition(1)["completeness"] == .1
    assert core.composition(0,2)["faithfulness"] == 1
    assert core.composition(0,2)["completeness"] == 0
    assert core.composition(0)["faithfulness"] is None


def test_metric_edges_duplicates_and_contradictions():
    case = core.analytical_scenarios()["cases"]["remote"]
    empty = core.metrics_for(case, [], [])
    assert empty["faithfulness"] is None and empty["precision_at_k"] is None
    assert empty["context_precision"] == 0 and empty["context_recall_claims"] == 0
    for ids, claims in [(["days","days"],[]),(["absent"],[]),(["days"],["remote3","remote3"]),(["days"],["remote3","remote5"]),(["days","archived"],["remote3"])]:
        with pytest.raises(ValueError):
            core.metrics_for(case, ids, claims)
    unrelated = core.metrics_for(case,["office"],["office"])
    assert unrelated["claim_correctness"] == 1 and unrelated["answer_completeness"] == 0
    unanswerable = core.analytical_scenarios()["cases"]["bonus"]
    result = core.metrics_for(unanswerable,[],[],abstained=True)
    assert result["context_recall_ids"] is None and result["abstention_policy_match"] == 1


def test_nested_recall_and_equivalent_evidence(data):
    recalls = [row["context_recall_claims"] for row in data["depth"]]
    assert recalls == sorted(recalls)
    assert recalls[6] == 1 and data["depth"][10]["retrieved_tokens"] > data["depth"][7]["retrieved_tokens"]
    c = data["retrieval"]
    result = core.metrics_for(c,["D5"],[])
    assert result["context_recall_ids"] == .2 and result["context_recall_claims"] == .5
    assert core.metrics_for(c,["D5","D3","D4"],[])["context_recall_claims"] == 1


def test_lexical_similarity_measured_before_projection(data):
    fixture = data["relevance"]
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer().fit(fixture["fit_sources"])
    for row in fixture["rows"]:
        vectors=vectorizer.transform([fixture["question"],*row["questions"]])
        expected=cosine_similarity(vectors[1:],vectors[:1]).mean()
        assert row["mean"] == pytest.approx(expected)
    assert fixture["rows"][0]["scores"] == fixture["rows"][1]["scores"]


@pytest.mark.parametrize("weights", [(-.1,.6,.5),(.2,.2,.2),(float('nan'),0,1),(1,0)])
def test_invalid_composite_weights(weights):
    with pytest.raises(ValueError):
        core.aggregates([1,1,.2],weights)


def test_aggregate_gate_and_zero_weight():
    result=core.aggregates([1,1,.2],[.45,.45,.1])
    assert result["weighted"] == pytest.approx(.92) and result["passes"] is False
    assert core.aggregates([1,1,0],[.5,.5,0])["geometric"] == 1
    assert core.aggregates([1,1,0])["geometric"] == 0


def test_generated_golden_integrity_and_reproducibility(data):
    cases=data["golden"]
    assert len(cases)==168 and core.golden_dataset()==cases
    assert core.golden_dataset(87)!=cases
    groups={}
    for case in cases:
        groups.setdefault(case["template_group"],set()).add(case["split"])
        required=set(case["reference_claims"])
        support={claim for doc in case["relevant_document_ids"] for claim in case["documents"][doc]["supports"]}
        assert required<=support
        assert case["answerable"]==bool(required)
        assert case["question_id"] and case["reference_answer"] and case["annotation_notes"]
    assert len(groups)==6 and all(len(splits)==1 for splits in groups.values())
    assert {name:sum(c["split"]==name for c in cases) for name in ("development","validation","held_out")}=={"development":84,"validation":28,"held_out":56}


def test_paired_bootstrap_and_statistics(data):
    assert core.paired_bootstrap([0,1],[.2,.8],seed=9)==core.paired_bootstrap([0,1],[.2,.8],seed=9)
    zero=core.paired_bootstrap([1,1],[1,1],["family","family"])
    assert zero["lower"]==zero["upper"]==0
    assert data["statistics"]["question"]["difference"]==pytest.approx(0)
    assert data["statistics"]["systems"]["A"]["categories"]["exceptions"]==1
    assert data["statistics"]["systems"]["B"]["categories"]["exceptions"]==pytest.approx(2/3)
    assert data["statistics"]["grouped"]==core.statistical_summary(data["comparison"])["grouped"]
    with pytest.raises(ValueError):
        core.paired_bootstrap([1],[1,2])


def test_simulated_evaluator_extremes(data):
    fixture=data["evaluator"]
    perfect=core.calibrate(fixture,0,0)
    assert perfect["agreement"]==perfect["kappa"]==1
    assert perfect["false_acceptance"]==perfect["false_rejection"]==0
    accept=core.calibrate(fixture,1,0)
    assert accept["apparent_faithfulness"]==accept["false_acceptance"]==1
    assert sum(map(sum,accept["matrix"]))==120
    assert core.calibrate(fixture)==core.calibrate(core.evaluator_fixture())
    with pytest.raises(ValueError):
        core.calibrate(fixture,-1,.1)


def test_release_critical_gate(data):
    assert data["release"]["A"]["values"]["critical_failure"]==0
    assert data["release"]["B"]["values"]["critical_failure"]==1
    assert data["release"]["B"]["passes"] is False
    assert data["release"]["B"]["proxy_available"]
    assert data["release"]["B"]["illustrative_aggregate"] > data["release"]["A"]["illustrative_aggregate"]
    assert data["release"]["B"]["defined_counts"]["faithfulness"] == 42
    assert data["release"]["B"]["aggregate_defined_cases"] == 40


def test_browser_math_parity(data,tmp_path):
    scenarios=[{"case":data["retrieval"],"ids":data["retrieval"]["ranking"][:k],"claims":[]} for k in range(11)]
    contract={"scenarios":scenarios,"fixture":data["evaluator"]}
    input_path=tmp_path/'input.json'
    input_path.write_text(json.dumps(contract),encoding='utf-8')
    code="const fs=require('fs');require(process.argv[1]);const d=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));console.log(JSON.stringify({scores:d.scenarios.map(s=>LabMath.score(s.case,s.ids,s.claims)),geometry:LabMath.geometry(90,3),aggregate:LabMath.aggregate([1,1,.2],[.45,.45,.1]),calibration:LabMath.calibrate(d.fixture,.15,.1),layout:LabMath.normalizeTitles({title:'Visible title',xaxis:{title:'Input K'},scene:{zaxis:{title:'Faithfulness'}},data:[{marker:{colorbar:{title:'Correctness'}},z:[0,1]}]})}));"
    run=subprocess.run(['node','-e',code,str(TOPIC/'visual_controls.js'),str(input_path)],text=True,capture_output=True,check=True)
    result=json.loads(run.stdout)
    for scenario,actual in zip(scenarios,result["scores"]):
        expected=core.metrics_for(scenario["case"],scenario["ids"],scenario["claims"])
        for key in actual:
            assert actual[key]==pytest.approx(expected[key]) if isinstance(expected[key],(int,float)) else actual[key]==expected[key]
    assert result["geometry"]["mean"]==pytest.approx(0,abs=1e-14)
    assert result["aggregate"]["weighted"]==pytest.approx(.92)
    assert result["calibration"]["matrix"]==data["calibration"]["matrix"]
    assert result["calibration"]["kappa"]==pytest.approx(data["calibration"]["kappa"])
    assert result["layout"]["title"] == {"text":"Visible title"}
    assert result["layout"]["xaxis"]["title"] == {"text":"Input K"}
    assert result["layout"]["scene"]["zaxis"]["title"] == {"text":"Faithfulness"}
    assert result["layout"]["data"][0]["marker"]["colorbar"]["title"] == {"text":"Correctness"}
    assert result["layout"]["data"][0]["z"] == [0,1]
