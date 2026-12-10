"""Explore a completed Day 103 run with a session-local deployment simulation."""

import argparse
from pathlib import Path

import streamlit as st

from registry_charts import (
    comparison_html, lineage_plotly, matrix_html, promotion_figure, rag_html, repro_html, telemetry_fig,
)
from registry_experiments import RUN_ROOT, read_run
from registry_lifecycle import default_thresholds, pareto_versions, promotion_policy


@st.cache_data(show_spinner=False, max_entries=4)
def load_report(run, manifest_mtime):
    return read_run(run)


def show_chart(figure, key, alt):
    st.plotly_chart(figure, key=key, width="stretch", config={"displaylogo": False}, alt=alt)


def registered_models(report, rows):
    chosen = st.selectbox("Registered version", list(rows), format_func=lambda v: f"v{v} · {rows[v]['label']}",
                          key="model_version")
    model = rows[chosen]
    cols = st.columns(3)
    cols[0].metric("Validation F1", f"{model['f1']:.4f}")
    cols[1].metric("Warm p95 / 32 rows", f"{model['p95_ms']:.3f} ms")
    cols[2].metric("Artifact size", f"{model['size_kib']:.1f} KiB")
    st.caption(f"Dataset {model['dataset']} · {model['algorithm']} · registered {model['registered_at_utc']}")
    st.text("Artifact SHA-256")
    st.code(model["artifact_sha256"], language=None)
    st.text("Dataset SHA-256")
    st.code(model["dataset_sha256"], language=None)
    st.caption(f"Run ID {model['run_id']} · validation alias v{report['validation_winner']}")


def tracking(report, rows):
    selected = st.multiselect("Versions to compare", list(rows), default=[1, 3], key="tracking_versions",
                              format_func=lambda v: f"v{v} · {rows[v]['label']}")
    st.dataframe([
        {"Version": f"v{v}", "Run": rows[v]["run_id"], "Dataset": rows[v]["dataset"],
         "Accuracy": rows[v]["accuracy"], "Precision": rows[v]["precision"],
         "Recall": rows[v]["recall"], "F1": rows[v]["f1"], "ROC-AUC": rows[v]["roc_auc"]}
        for v in selected
    ], hide_index=True, alt="Selected versions and their validation metrics")
    for v in selected:
        st.write(f"**v{v} parameters**")
        st.json(rows[v]["parameters"], expanded=False)
    with st.expander("Source fingerprints and runtime"):
        st.json({"source": report["configuration"]["source"], "runtime": report["configuration"]["environment"]})


def promotion(report):
    rows = report["versions"]
    suggested = default_thresholds(rows)
    left, middle, right = st.columns(3)
    thresholds = {
        "min_f1": left.slider("Minimum validation F1", 0.0, 1.0, suggested["min_f1"], .005,
                              key="minimum_f1", format="%.4f"),
        "max_p95_ms": middle.slider("Maximum batch p95 (ms)", 0.0, max(r["p95_ms"] for r in rows) * 1.5,
                                    suggested["max_p95_ms"], .02, key="maximum_latency"),
        "max_kib": right.slider("Maximum artifact size (KiB)", 0.0, max(r["size_kib"] for r in rows) * 1.5,
                                suggested["max_kib"], .1, key="maximum_size"),
    }
    policy = promotion_policy(rows, **thresholds)
    frontier = pareto_versions(rows)
    st.write("**Eligible:** " + (", ".join(f"v{v}" for v in policy["eligible"]) or "none"))
    winner = policy["selected"]
    st.write(f"**Policy selection:** {f'v{winner}' if winner else 'none'} · "
             "**Pareto frontier:** " + ", ".join(f"v{v}" for v in frontier))
    show_chart(promotion_figure(rows, thresholds), "promotion_chart",
               "Models by validation F1, artifact size and p95 latency, with policy selection")
    st.caption("The gates are inclusive. The artifact-size cap describes storage. "
               "The frontier is calculated on all measured versions.")


def reproducibility(report):
    chart = repro_html(report)
    show_chart(chart, "reproducibility_chart",
               "Predicted probabilities and absolute differences for the selected reproduction scenario")
    atol = st.number_input("Absolute probability tolerance", min_value=0.0, max_value=1.0,
                           value=report["configuration"]["atol"], step=.0001, format="%.2e", key="atol")
    st.dataframe([
        {"Scenario": item["label"], "Maximum absolute difference": item["max_abs"],
         "Mean absolute difference": item["mean_abs"], "Class agreement": item["agreement"],
         "SHA-256 equal": item["hash_equal"], "Within tolerance": item["max_abs"] <= atol,
         "Validation F1": item["metrics"]["f1"], "Validation ROC-AUC": item["metrics"]["roc_auc"]}
        for item in report["reproducibility"]
    ], hide_index=True, alt="Probability agreement and byte identity under five measured comparisons")
    st.caption("The table applies your tolerance with zero relative tolerance. The chart displays the run's original check.")


def integrity(report):
    result = report["integrity"]
    changed = st.toggle("Inspect the one-byte copy", key="integrity_copy")
    columns = st.columns(2)
    columns[0].metric("Byte offset", f"{result['offset']:,}")
    columns[1].metric("Different digest bits", f"{result['hamming_bits']} / 256" if changed else "0 / 256")
    st.text("Expected SHA-256")
    st.code(result["expected"], language=None)
    if changed:
        st.text(f"Observed SHA-256 after byte 0x{result['original_byte']:02x} → 0x{result['changed_byte']:02x}")
        st.code(result["observed"], language=None)
        st.error("Digest mismatch. The copy was rejected before deserialization.")
    else:
        st.success("Original artifact matched the recorded digest.")
    st.caption("A matching digest relies on a trusted reference and does not authenticate its publisher.")


def deployment(report):
    events = report["lifecycle"]
    st.caption("Simulated approvals, serving revisions and telemetry. Actions affect only this session.")
    key = "sim_step_" + report["run_id"]
    step = st.session_state.get(key, 4)

    with st.container(horizontal=True):
        if st.button("Move champion alias", key="promote", disabled=step != 4):
            step = 5
        if st.button("Advance simulated rollout", key="rollout", disabled=step != 5):
            step = 8
        if st.button("Restore previous endpoint", key="rollback", disabled=step != 8):
            step = 9
        if st.button("Reconcile aliases", key="reconcile", disabled=step != 9):
            step = 10
        if st.button("Reset simulation", key="reset"):
            step = 4
    st.session_state[key] = step
    event = events[step]
    columns = st.columns(3)
    columns[0].metric("Champion alias", f"v{event['champion']}")
    columns[1].metric("Serving", " + ".join(f"v{e['version']}" for e in event["serving"]))
    columns[2].metric("Approval", event["approval"])
    st.write("**Serving revisions:** " + ", ".join(f"{rev} at {pct}%" for rev, pct in event["traffic_pct"].items()))
    st.write(f"**Recorded rollback target:** {event['rollback_target']['revision']}")
    st.write(f"**Latest event:** {event['event']}")
    with st.expander("Chronological event log"):
        st.dataframe([
            {"Event": e["event"], "Champion": e["champion"], "Candidate": e["candidate"],
             "Serving": ", ".join(state["revision"] for state in e["serving"]), "Approval": e["approval"]}
            for e in events[:step + 1]
        ], hide_index=True, alt="Simulated registry and serving changes in time order")
    show_chart(telemetry_fig(report["telemetry"]), "deployment_chart",
               "Synthetic traffic, request volume, latency, errors, success and utilization by serving version")


def rag(report):
    releases = {entry["release"]: entry for entry in report["rag"]}
    selected = st.radio("Release manifest", list(releases), horizontal=True, key="rag_release")
    manifest = releases[selected]
    st.write(manifest["question"])
    st.dataframe(manifest["evidence"], hide_index=True,
                 alt="Measured TF-IDF results for the selected synthetic corpus")
    with st.expander("Component versions"):
        st.json(manifest["components"])
    show_chart(rag_html(report["rag"], selected=list(releases).index(selected), show_selector=False), "rag_chart",
               "Illustrative RAG components and dependencies across the three application releases")
    show_chart(matrix_html(report), "release_matrix",
               "Changed component identities in measured ML and illustrative RAG releases")
    st.caption("TF-IDF retrieval ran locally on synthetic documents. Provider model and prompt are illustrative identifiers.")


def main():
    st.set_page_config(page_title="Day 103 · Model Registry Explorer", layout="wide")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    args, _ = parser.parse_known_args()
    st.title("Model Registry Explorer")
    choices = [path for path in RUN_ROOT.glob("run-*") if (path / "complete.json").is_file()]
    if args.run_dir is None and not choices:
        st.info("Generate a run with python visualize.py before opening the explorer.")
        return
    run = args.run_dir.resolve() if args.run_dir is not None else max(
        choices, key=lambda path: (path / "complete.json").stat().st_mtime_ns
    )
    try:
        report = load_report(run, (run / "complete.json").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Run could not be verified: {exc}")
        return
    rows = {r["version"]: r for r in report["versions"]}
    st.caption(f"Day 103 · {report['configuration']['n_samples']:,} synthetic rows · "
               f"{report['backend']} · interpretation review pending")
    summary = st.columns(3)
    summary[0].metric("Registered versions", len(rows))
    summary[1].metric("Training snapshots", len(report["datasets"]))
    summary[2].metric("Holdout evaluated", f"v{report['validation_winner']}")

    labels = ["Registered models", "Experiment tracking", "Model lineage", "Model comparison",
              "Promotion policy", "Reproducibility", "Artifact integrity", "Deployment simulation",
              "RAG release versioning"]
    tabs = st.tabs(labels, key="lab_tab", on_change="rerun")
    with tabs[0]:
        if tabs[0].open:
            registered_models(report, rows)
    with tabs[1]:
        if tabs[1].open:
            tracking(report, rows)
    with tabs[2]:
        if tabs[2].open:
            comparison = st.selectbox("Version to trace against v1", list(rows)[1:], index=4, key="lineage_version")
            show_chart(lineage_plotly(report, comparison), "lineage_chart",
                       "Dataset, source, training and evaluation dependencies for two registered versions")
    with tabs[3]:
        if tabs[3].open:
            policy = promotion_policy(report["versions"], **default_thresholds(report["versions"]))
            show_chart(comparison_html(report, policy), "comparison_chart",
                       "Measured validation, runtime, size and model complexity across versions")
    with tabs[4]:
        if tabs[4].open:
            promotion(report)
    with tabs[5]:
        if tabs[5].open:
            reproducibility(report)
    with tabs[6]:
        if tabs[6].open:
            integrity(report)
    with tabs[7]:
        if tabs[7].open:
            deployment(report)
    with tabs[8]:
        if tabs[8].open:
            rag(report)


if __name__ == "__main__":
    main()
