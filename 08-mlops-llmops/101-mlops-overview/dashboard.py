"""Unified local MLOps Visual Lab. Start with streamlit run dashboard.py."""

from dataclasses import replace
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab_experiments import RegistryLab, latest_tracking, new_directory, train_experiments
from lab_rendering import (density_figure, dependency_figure, drift_figure, gantt_figure,
                           lifecycle_draw, monitoring_figure, parallel_figure, plotly_style,
                           selection_figure)
from lab_statistics import SCENARIOS, drift_metrics, drift_study, recovery_study
from lab_workflows import (STRATEGIES, automation_events, default_tasks, dependency_graph,
                           deployment, lifecycle_events, promotion, schedule)

st.set_page_config(page_title="MLOps Visual Lab · Day 101", layout="wide")
st.title("MLOps Visual Lab")
st.caption("Day 101 · Synthetic educational data · Real local tracking; simulated orchestration and serving. Interpretations require author review.")

SECTIONS = ("MLOps Lifecycle", "Experiment Tracking", "Model Selection and Pareto Front",
            "ML Pipeline Simulator", "Model Registry", "Deployment Strategies", "Drift Detection",
            "Production Monitoring", "Quality Gates", "CI/CD/CT", "DevOps vs. MLOps vs. LLMOps")


def reset_controls():
    for key in list(st.session_state):
        if key.startswith("control_"):
            del st.session_state[key]


@st.cache_data(max_entries=12, show_spinner="Calculating synthetic windows…")
def cached_drift(seed, scenario, n, onset, shift, scale, angle):
    return drift_study(seed, scenario, n=n, onset=onset, shift=shift, scale=scale, angle=angle)


@st.cache_data(max_entries=6, show_spinner="Evaluating delayed-label recovery…")
def cached_recovery(seed, outcome, delay, onset):
    return recovery_study(seed, outcome, delay=delay, onset=onset)


def chart(fig, alt, key=None):
    st.plotly_chart(fig, width="stretch", alt=alt, key=key)


def theory(text, suggestion, limitation):
    st.markdown(text)
    st.caption("Try: " + suggestion)
    st.caption("Boundary: " + limitation)


with st.sidebar:
    section = st.selectbox("Explore a mechanism", SECTIONS, key="navigation")
    seed = st.number_input("Random seed", min_value=0, max_value=1000000, value=101, key="control_seed")
    st.button("Reset simulation controls", on_click=reset_controls, key="reset_controls")
    st.caption("No cloud calls, paid APIs or infrastructure changes.")

report = st.session_state.get("tracking_report") or latest_tracking()
st.header(section)

if section == "MLOps Lifecycle":
    theory("Artifacts and evidence cross different decision boundaries. Drift feedback ends at investigation until another decision authorizes training.",
           "Reject the quality gate and inspect which stages cannot proceed.", "Lifecycle and deployment stages are a state simulation, separate from actual tracked fits.")
    passes = st.toggle("Candidate passes the quality gate", value=True, key="control_lifecycle_pass")
    events = lifecycle_events(passes)
    frame = st.slider("Lifecycle event", 0, len(events) - 1, 0, key="control_lifecycle_frame")
    fig = plt.figure(figsize=(12, 7))
    metric_text = f"Tracked context: {report['selected']} · test AUC {report['test_quality']['auc']:.4f}" if report else "Illustrative gate replay; no tracked score loaded"
    lifecycle_draw(events, metric_text)(fig, frame)
    st.pyplot(fig, alt="Current lifecycle stage, artifact availability and stage statuses; rejected candidates stop before registration.")
    plt.close(fig)
    st.dataframe(pd.DataFrame(events[frame]["status"].items(), columns=["Stage", "Status"]), hide_index=True,
                 alt="Lifecycle status table with explicit pending, running, completed or failed states.")

elif section == "Experiment Tracking":
    theory("The six configurations share the same train/validation/test identities. Only the validation winner is evaluated on test data.",
           "Brush a parallel-coordinate axis, then compare configurations within a model family.", "Local single-row timings are noisy; hypothetical cost is not a bill or cloud estimate.")
    if st.button("Run six tracked local experiments", key="run_tracking"):
        directory = new_directory()
        st.session_state.tracking_report = train_experiments(directory / "tracking", int(seed), quick=True)
        st.session_state.pop("registry_lab", None)
        st.rerun()
    if report:
        table = pd.DataFrame(report["rows"])
        chart(plotly_style(px.bar(table, x="name", y="validation_auc", color="family"), "Compare validation quality"),
              "Measured validation ROC-AUC for six configurations on the same synthetic split.")
        chart(parallel_figure(report), "Brushable model family, hyperparameter, quality, fit duration, inference timing and artifact size.")
        chart(plotly_style(px.scatter(table, x="training_seconds", y="latency_ms", color="family", text="name"),
                           "Fit duration and inference time measure different work", "Measured local elapsed time; not production latency"),
              "Measured training seconds versus warmed single-row inference p95 milliseconds.")
        st.dataframe(table.drop(columns="timing_samples_ms"), hide_index=True,
                     alt="Actual run IDs, dataset fingerprints, parameters, timings, quality and model artifact URIs.")
        st.write({"selected_on_validation": report["selected"], "selected_test_quality": report["test_quality"],
                  "dataset": report["configuration"]["dataset_sha256"], "seed": report["seed"]})
    else:
        st.info("Generate tracking evidence using the button or visualizations.py --experiment tracking. Other simulations do not require training.")

elif section == "Model Selection and Pareto Front":
    theory("A model is feasible only if every constraint passes. Nondominated candidates trade off quality, latency and cost.",
           "Tighten latency or cost until no model is feasible; rotate the scene and compare the table.",
           "Cost units/1000 = .02 + .04 × measured p95 ms + .002 × artifact MiB. These coefficients are hypothetical; size is measured serialized bytes.")
    if report:
        max_l = max(row["latency_ms"] for row in report["rows"]) * 1.5
        max_c = max(row["hypothetical_cost"] for row in report["rows"]) * 1.5
        latency = st.slider("Maximum local p95 (ms)", 0.0, max_l, max_l, key="control_selection_latency")
        cost = st.slider("Maximum hypothetical cost / 1000", 0.0, max_c, max_c, key="control_selection_cost")
        quality = st.slider("Minimum validation ROC-AUC", 0.5, 1.0, 0.8, key="control_selection_quality")
        fig, table = selection_figure(report["rows"], latency, cost, quality)
        chart(fig, "Measured quality, local timing and hypothetical cost with adjustable feasibility planes; amber rings identify Pareto candidates.")
        st.metric("Feasible candidates", int(table.feasible.sum()))
        st.dataframe(table[["name", "latency_pass", "cost_pass", "quality_pass", "feasible", "pareto", "best"]],
                     alt="Each constraint result, overall feasibility, Pareto membership and selected feasible model.", hide_index=True)
    else:
        st.info("Run Experiment Tracking first to supply real quality and timing measurements.")

elif section == "ML Pipeline Simulator":
    theory("Dependency-ready tasks compete for finite workers. Failed attempts consume simulated duration before retries.",
           "Fail train_B twice, or deny the gate, and inspect skipped descendants.", "Virtual seconds assume identical workers and zero scheduling/transfer overhead; no actual parallel jobs run.")
    workers = st.slider("Worker slots", 1, 6, 3, key="control_workers")
    duration = st.slider("Model B duration (simulated seconds)", 1, 20, 9, key="control_duration")
    failure = st.selectbox("Task with injected failures", ("None", "schema", "train_B"), key="control_failure")
    attempts = st.slider("Injected failed attempts", 0, 3, 1, key="control_fail_attempts")
    gate = st.toggle("Quality gate passes", True, key="control_pipeline_gate")
    tasks = [replace(task, duration=duration) if task.name == "train_B" else task for task in default_tasks()]
    result = schedule(tasks, workers, {} if failure == "None" else {failure: attempts}, gate, int(seed))
    chart(gantt_figure(result), "Virtual task attempts show dependency order, retries, failures and finite-worker scheduling.")
    st.write({"ideal_critical_path_seconds": result["critical"]["duration"], "sequential_no_failure_seconds": result["critical"]["sequential_duration"],
              "simulated_makespan_seconds": result["makespan"], "statuses": result["statuses"]})

elif section == "Model Registry":
    theory("Versions and aliases are stored in a real local MLflow registry. Approval is simulated session metadata; serving is a separately loaded local model.",
           "Load v1, promote v2's alias, verify serving remains v1, then explicitly deploy or roll back.",
           "These actions mutate only a uniquely named local educational registry, never an inference service or author approval.")
    if report:
        if "registry_lab" not in st.session_state:
            st.session_state.registry_lab = RegistryLab(report)
        lab = st.session_state.registry_lab
        row_name = st.selectbox("Tracked artifact to register", [r["name"] for r in report["rows"]], key="control_registry_run")
        if st.button("Register selected artifact", key="register_artifact"):
            lab.register(next(r for r in report["rows"] if r["name"] == row_name))
        if lab.versions:
            version = st.selectbox("Registry version", list(lab.versions), key="control_registry_version")
            action = st.selectbox("Local registry action", ("Approve (simulated)", "Reject", "Assign challenger", "Promote champion alias", "Deploy locally", "Rollback locally"), key="control_registry_action")
            if st.button("Apply local action", key="apply_registry"):
                try:
                    if action.startswith("Approve"):
                        lab.review(version)
                    elif action == "Reject":
                        lab.review(version, False)
                    elif action == "Assign challenger":
                        lab.alias(version)
                    elif action == "Promote champion alias":
                        lab.alias(version, "champion")
                    else:
                        lab.deploy(version)
                except ValueError as exc:
                    st.error(str(exc))
            st.metric("Model loaded for local serving simulation", "v" + lab.serving if lab.serving else "None")
            st.dataframe(pd.DataFrame(lab.snapshot()), hide_index=True, alt="Real local versions and aliases alongside separate simulated approval and loaded-model state.")
            st.code("\n".join(lab.events))
    else:
        st.info("Run Experiment Tracking first to produce model artifacts for the local registry.")

elif section == "Deployment Strategies":
    theory("Serving strategy determines which response controls the user's outcome. A shadow response is measured but never returned.",
           "Increase candidate errors, change canary allocation and inspect the exact request where rollback becomes active.",
           "Requests, errors and latencies are simulated. A/B users retain randomized arm assignment; sequential safety stopping is not causal inference.")
    strategy = st.selectbox("Routing strategy", STRATEGIES, key="control_strategy")
    fraction = st.select_slider("Candidate traffic fraction", options=[0.05, 0.1, 0.25, 0.5, 1.0], value=0.1, key="control_fraction")
    errors = st.slider("Candidate simulated error probability", 0.0, 0.5, 0.12, key="control_candidate_errors")
    threshold = st.slider("Rollback error threshold", 0.0, 0.5, 0.08, key="control_rollback_threshold")
    result = deployment(strategy, fraction, seed=int(seed), candidate_error=errors, max_error=threshold)
    rows = result["rows"]
    chart(plotly_style(px.scatter(rows, x="request", y="simulated_latency_ms", color="serving", symbol="mirrored"),
                       "Traffic routing with safety rollback", "All errors and milliseconds are simulated"),
          "Request-level simulated routing, shadow mirroring and latency; each point records the model determining the response.")
    st.write({"user_responses": rows.serving.value_counts().to_dict(), "candidate_calls": result["candidate_requests"],
              "shadow_mirrors": int(rows.mirrored.sum()), "rolled_back": result["rolled_back"]})
    st.dataframe(rows, hide_index=True, alt="Request routing, user assignment, candidate mirroring, simulated latency and rollback state.")

elif section == "Drift Detection":
    theory("Input distributions, conditional labels, predictions and predictive quality are measured separately. All labels are generated from an explicit joint mechanism.",
           "Compare harmless shift, harder covariate shift and concept rotation; note that variance shift can leave mean shift small.",
           "PSI/JS use shared reference-defined bins and +0.5 count smoothing including overflow bins. JS is divergence in nats; KS is a statistic, not a p-value. Thresholds are heuristic.")
    scenario = st.selectbox("Distribution scenario", SCENARIOS, key="control_scenario")
    feature = st.selectbox("Inspect feature", [0, 1], key="control_feature")
    n = st.slider("Observations per monitoring window", 100, 2000, 600, 100, key="control_window_n")
    onset = st.slider("Drift onset window", 0, 9, 4, key="control_drift_onset")
    shift = st.slider("Marginal mean shift (raw units)", 0.0, 4.0, 2.0, key="control_shift")
    scale = st.slider("Relevant-feature scale after shift", 0.1, 2.0, 0.2, key="control_scale")
    angle = st.slider("Conditional boundary rotation (degrees)", 0.0, 180.0, 80.0, key="control_angle")
    limit = st.slider("Mean-shift investigation threshold (SD)", 0.0, 3.0, 0.5, key="control_drift_limit")
    study = cached_drift(int(seed), scenario, n, onset, shift, scale, angle)
    if study["rows"].auc.isna().any():
        st.info("ROC-AUC is undefined in windows containing only one target class. Missing points are gaps, not zero quality.")
    window = st.slider("Inspect monitoring window", 0, 11, 11, key="control_drift_window")
    fig = drift_figure(study, window, feature)
    st.pyplot(fig, alt="Current and reference feature/prediction distributions, true conditional boundary and measured confusion counts.")
    plt.close(fig)
    chart(density_figure(study, feature), "Empirical feature density across windows with meaningful feature, time and density axes.")
    st.write({"inspected_feature_metrics": drift_metrics(study["reference"]["X"][:, feature], study["samples"][window]["served"][:, feature])})
    chart(plotly_style(px.line(study["rows"], x="window", y=["auc", "f1", "max_mean_shift", "prediction_js"]),
                       "Quality and drift are different measurements", "Axes share a panel for inspection; values have different units"),
          "Measured synthetic AUC, F1, mean shift in SD and prediction JS divergence, computed for each window.")
    st.write({"mean_shift_alert": bool(study["rows"].iloc[window].max_mean_shift > limit),
              "maximum_mean_shift": float(study["rows"].iloc[window].max_mean_shift)})
    st.dataframe(study["rows"].drop(columns="confusion"), hide_index=True, alt="Actual per-window quality and drift statistics with clearly named metrics.")

elif section == "Production Monitoring":
    theory("A prediction is frozen at arrival. Its quality becomes observable only after the configured label delay; release decisions use the mature cohort.",
           "Compare a useful update, a corrupted-label candidate and a release-time transform defect that triggers rollback.",
           "Training and validation cohorts are disjoint synthetic samples. Delay and release state are simulated; quality is measured. Retrospective quality is unavailable to the controller at arrival.")
    outcome = st.selectbox("Candidate outcome scenario", ("improves", "rejected", "rollback"), key="control_outcome")
    delay = st.slider("Label delay (windows)", 0, 5, 2, key="control_label_delay")
    onset = st.slider("Concept-change onset", 2, 8, 4, key="control_recovery_onset")
    study = cached_recovery(int(seed), outcome, delay, onset)
    fig = monitoring_figure(study)
    st.pyplot(fig, alt="Delayed observable quality, retrospective quality, drift diagnostics and version actually used at arrival.")
    plt.close(fig)
    st.dataframe(pd.DataFrame(study["events"]), hide_index=True, alt="Computed alert, investigation, candidate validation, release and rollback events with evidence windows.")
    st.dataframe(study["rows"], hide_index=True, alt="Per-window measured synthetic AUC/F1, label availability, model version and explicitly simulated operational metrics.")

elif section == "Quality Gates":
    theory("Every mandatory Boolean must pass. Passing this illustrative policy means eligibility; deployment authorization remains a separate decision.",
           "Raise quality but exceed latency; then meet absolute quality without improving on the incumbent.", "All values on this page are hypothetical policy inputs. No timing or cost is measured here.")
    auc = st.slider("Candidate ROC-AUC", 0.0, 1.0, 0.92, key="control_gate_auc")
    incumbent = st.slider("Incumbent ROC-AUC", 0.0, 1.0, 0.88, key="control_gate_incumbent")
    minimum = st.slider("Minimum quality", 0.0, 1.0, 0.85, key="control_gate_minimum")
    improvement = st.slider("Minimum required improvement", 0.0, 0.2, 0.005, 0.005, key="control_gate_improvement")
    latency = st.number_input("Candidate hypothetical p95 (ms)", min_value=0.0, value=60.0, key="control_gate_latency")
    max_latency = st.number_input("Maximum hypothetical p95 (ms)", min_value=0.0, value=100.0, key="control_gate_max_latency")
    cost = st.number_input("Candidate hypothetical cost / 1000", min_value=0.0, value=0.25, key="control_gate_cost")
    max_cost = st.number_input("Maximum hypothetical cost / 1000", min_value=0.0, value=0.4, key="control_gate_max_cost")
    error = st.slider("Candidate hypothetical error rate", 0.0, 1.0, 0.01, key="control_gate_error")
    max_error = st.slider("Maximum hypothetical error rate", 0.0, 1.0, 0.02, key="control_gate_max_error")
    result = promotion({"auc": auc, "latency_ms": latency, "cost": cost, "error_rate": error}, incumbent,
                       minimum, improvement, max_latency, max_cost, max_error)
    st.metric("Overall eligibility", "Eligible" if result["eligible"] else "Rejected")
    st.dataframe(pd.DataFrame([{"Gate": name, "Passed": value} for name, value in result["checks"].items()]),
                 hide_index=True, alt="Individual Boolean quality, improvement, latency, cost and error gates with explicit pass/fail values.")

elif section == "CI/CD/CT":
    theory("Triggers initiate different workflows. A monitoring event can request investigation without training or release.",
           "Switch from a code change to a monitoring alert, then compare delivery with an explicit approval step.", "Transitions and maturity levels are conceptual reference mechanisms, not executed CI or a universal maturity score.")
    trigger = st.selectbox("Workflow trigger", ("Code change", "New data", "Schedule", "Monitoring alert", "Manual approval"), key="control_trigger")
    approval = st.toggle("Required release approval recorded", False, key="control_approval")
    steps = automation_events(trigger, approval)
    st.dataframe(pd.DataFrame({"Order": range(1, len(steps) + 1), "Action": steps}), hide_index=True,
                 alt="Trigger-specific CI, training, investigation and release actions; approvals are explicit.")
    st.markdown("**Automation reference:** Level 0 uses manual jobs; Level 1 automates the training pipeline; Level 2 validates and delivers versioned pipelines through CI/CD. Manual release approval can exist at any suitable level.")
    st.markdown("**Conceptual Google Cloud mapping:** BigQuery/Cloud Storage → Vertex AI Pipelines → Experiments/Model Registry → managed endpoints or Cloud Run → Model Monitoring/Cloud Monitoring. Service choices do not constitute an executed deployment.")

else:
    theory("Version the application dependency set, not just a model file. A changed embedding model affects the index and downstream evaluation.",
           "Select Embedding model, Prompt or Code and compare their downstream obligations.", "The architecture graph is illustrative; descendant traversal is computed. It invokes no provider or LLM.")
    graph = dependency_graph()
    component = st.selectbox("Changed component", list(graph), index=list(graph).index("Embedding model"), key="control_component")
    chart(dependency_figure(component), "Selected component and computed downstream components requiring rebuild, evaluation or release review.")
    st.write({"selected": component, "downstream": sorted(nx.descendants(graph, component))})
