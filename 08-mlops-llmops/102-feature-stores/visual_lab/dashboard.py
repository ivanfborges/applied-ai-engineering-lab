"""Local interactive dashboard for the synthetic Feature Stores lab."""

from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visual_lab import charts as chart
from visual_lab.experiments import (PARITY_CASES, arrival_history, arrival_window, availability, coverage_metrics, drift_cohorts, freshness_grid,
                                    freshness_metrics, freshness_replay, freshness_strategies, parity_fixture,
                                    parity_metrics, parity_pairs, retrieval_trace)
from visual_lab.model_eval import evaluate, prepare_evaluation
from visual_lab.simulation import DAY, FEATURES, HOUR, REGISTRY, START, Config, FeatureHistory, generate, with_arrival_clocks


SECTIONS = {
    "Architecture": "See where history, publication and metadata enter the model lifecycle.",
    "Point-in-time join": "Inspect the feature revision a prediction could read at a given cutoff.",
    "Late arrivals": "Trace the gap between event, ingestion and availability clocks.",
    "Training–serving skew": "Compare transformations on aligned rows and observe population drift separately.",
    "Freshness and materialization": "Compare successful publications, delay and failed refresh jobs.",
    "Freshness trade-off": "Rotate the simulated surface or use the contour to choose a freshness budget.",
    "Temporal model evaluation": "Fit two logistic regressions and replay four feature paths on the same holdout.",
    "Availability and TTL": "See which entity–time pairs return fresh, stale, expired or missing values.",
    "Feature reuse and versioning": "Trace which consumers inherit a version change.",
    "Retrieval mechanics": "Trace the candidate rows and dictionary reads used by each lookup.",
}


@st.cache_data(max_entries=4, show_spinner="Generating synthetic transactions and feature history…")
def dataset_for(config: Config):
    return generate(config)


@st.cache_resource(max_entries=4)
def history_for(config: Config):
    return FeatureHistory(dataset_for(config).history)


@st.cache_data(max_entries=4)
def parity_for(config: Config):
    data = dataset_for(config)
    fixture = parity_fixture(data, history_for(config), config.ttl_hours)
    return fixture, drift_cohorts(data, fixture)


@st.cache_data(max_entries=6)
def grid_for(seed: int, failure: float):
    return freshness_grid(list(range(30, 301, 30)), list(range(0, 181, 20)), [60, 90, 120, 150, 180, 210, 240],
                          seed=seed, failure=failure)


@st.cache_data(max_entries=4)
def run_model(config: Config):
    return evaluate(prepare_evaluation(dataset_for(config), history_for(config), config.ttl_hours))


def plot(fig: go.Figure, alt: str, *, zoom: bool = False):
    st.plotly_chart(fig, alt=alt, theme=None, width="stretch", config={"displaylogo": False, "scrollZoom": zoom})


def cards(*items):
    for column, (name, value) in zip(st.columns(len(items)), items):
        column.metric(name, value, border=True)


def show(value, *, precision=2) -> str:
    return "Missing" if value is None or pd.isna(value) else f"{value:,.{precision}f}"


def sidebar_config() -> Config:
    config = st.session_state.setdefault("config", Config(customers=48, days=42))
    with st.sidebar.expander("Synthetic data settings"):
        with st.form("data_config"):
            seed = st.number_input("Seed", 0, 10_000_000, config.seed)
            customers = st.number_input("Customers", 8, 150, config.customers)
            days = st.number_input("Duration (days)", 18, 90, config.days)
            rate = st.number_input("Mean transactions per customer/day", .25, 8.0, config.transactions_per_day, step=.25)
            amount = st.number_input("Median transaction amount", 5.0, 1000.0, config.median_amount, step=5.0)
            delay = st.number_input("Mean ingestion delay (hours)", 0.0, 24.0, config.ingestion_hours, step=.25)
            late = st.number_input("Late-arrival fraction", 0.0, .8, config.late_probability, step=.01)
            late_hours = st.number_input("Additional late delay (hours)", 0.0, 72.0, config.late_hours)
            dropped = st.number_input("Missing source observation fraction", 0.0, .8, config.missing_probability, step=.01)
            process = st.number_input("Processing delay (hours)", 0.0, 12.0, config.processing_hours, step=.25)
            failed = st.number_input("Failed history computation fraction", 0.0, .8, config.snapshot_failure, step=.01)
            cadence = st.selectbox("Feature computation interval (hours)", [4, 6, 12, 24], index=[4, 6, 12, 24].index(config.snapshot_hours))
            ttl = st.slider("Default retrieval TTL (hours)", 1, 120, config.ttl_hours)
            submitted = st.form_submit_button("Apply synthetic data settings")
        if submitted:
            config = replace(config, seed=seed, customers=customers, days=days, transactions_per_day=rate,
                             median_amount=amount, ingestion_hours=delay, late_probability=late, late_hours=late_hours,
                             missing_probability=dropped, processing_hours=process, snapshot_failure=failed,
                             snapshot_hours=cadence, ttl_hours=ttl, freshness_hours=min(24, ttl))
            st.session_state.config = config
    return config


def architecture(config: Config):
    data = dataset_for(config)
    mode = st.segmented_control("Read path", ["Training", "Inference"], default="Training") or "Training"
    cards(("Raw synthetic events", f"{len(data.events):,}"), ("Historical v1 rows", f"{len(data.history) // 2:,}"),
          ("Prediction requests", f"{len(data.requests):,}"))
    plot(chart.architecture_chart(mode), f"{mode} path across historical and online feature stores")
    st.caption("Solid edges move feature values. Dashed edges carry metadata. Historical retrieval uses an entity and cutoff, while online serving reads an entity key from an already published snapshot.")
    if mode == "Inference":
        refresh = st.sidebar.slider("Refresh interval (minutes)", 30, 240, 120, step=30)
        reads, jobs = freshness_replay(refresh, round(config.ingestion_hours * 60), period=720, seed=config.seed)
        st.dataframe(jobs, hide_index=True, alt="Materialization schedule and job outcomes")
        st.caption(f"{reads['age'].notna().sum()} of {len(reads)} virtual minute reads have a published value under this cadence.")
    else:
        st.dataframe(data.requests.head(10), hide_index=True, alt="Training entity, prediction and label cutoffs")


def point(config: Config):
    data = dataset_for(config)
    entity = st.sidebar.selectbox("Customer", data.accounts["entity_id"])
    feature = st.sidebar.selectbox("Feature", list(FEATURES), index=1)
    hour = st.sidebar.slider("Prediction cutoff (hours since Jan 1 UTC)", 0, config.days * 24, 108)
    ttl = st.sidebar.slider("Lookup TTL (hours)", 0, 120, config.ttl_hours)
    respect = st.sidebar.toggle("Require availability by cutoff", value=True)
    fig, values = chart.point_chart(history_for(config), entity, feature, START + hour * HOUR, ttl, respect)
    cards(("Selected feature", show(values["selected"])), ("Latest overall", show(values["latest"])), ("Lookup status", values["status"]))
    plot(fig, "Feature event and availability times around the prediction cutoff")
    st.caption(f"{FEATURES[feature].description}. Selected event {values['event_time'] or 'missing'}, available {values['available_at'] or 'missing'}. "
               f"The latest-overall candidate was effective at {values['latest_time'] or 'missing'}.")


def arrivals(config: Config):
    multiplier = st.sidebar.slider("Ingestion delay multiplier", 0.0, 4.0, 1.0, step=.25)
    hour = st.sidebar.slider("Cutoff (hours since Jan 1 UTC)", 48, 120, 84)
    dataset = dataset_for(config)
    data = with_arrival_clocks(arrival_window(dataset), config, multiplier)
    cutoff = START + hour * HOUR
    figure, metrics = chart.arrivals_chart(data, cutoff)
    entity, history = arrival_history(dataset, config, multiplier)
    selected = history.inspect(entity, cutoff, config.ttl_hours * HOUR).record
    count = None if selected is None else selected["count_24h"]
    coverage = f"{metrics['coverage']:.1%}" if metrics["past"] else "No past events"
    cards(("Visible past events", metrics["available"]), ("Late at cutoff", metrics["delayed"]), ("Past-event coverage", coverage))
    plot(figure, "Scatterplot comparing event and availability time with a shared cutoff")
    st.caption(f"Customer {entity} retrieves a 24-hour count of {show(count, precision=0)} using the recomputed history. "
               f"Across the plotted raw sample, {metrics['event_time_only']} past observations qualify by event time. "
               "The coverage denominator includes source drops. Hover to inspect ingestion.")


def skew(config: Config):
    case = st.sidebar.selectbox("Parity scenario", PARITY_CASES, index=1)
    severity = st.sidebar.slider("Exposure probability", 0.0, 1.0, 1.0, step=.05)
    tolerance = st.sidebar.number_input("Absolute match tolerance", 0.0, 100.0, .25, step=.05)
    fixture, cohorts = parity_for(config)
    pairs = parity_pairs(fixture, case, severity)
    metrics = parity_metrics(pairs, tolerance)
    cards(("Paired present", metrics["both_present"]), ("Mean absolute error", show(metrics["mae"])),
          ("Tolerance match", f"{metrics['tolerance_match']:.1%}"))
    plot(chart.parity_chart(pairs, case, tolerance, cohorts), "Paired parity, residuals, distribution drift and match rates")
    st.dataframe(pd.DataFrame([metrics]), hide_index=True, alt="Numerical training–serving parity metrics")
    st.caption("Match rates and errors use pairs with both values present. Missingness and version-mismatch rates use all aligned requests. The population view compares activity cohorts under the same transform.")


def freshness(config: Config):
    initial = min(240, config.materialization_hours * 60)
    interval = st.sidebar.slider("Batch refresh interval (min)", 30, 240, initial, step=30)
    delay = st.sidebar.slider("Source delay (min)", 0, 180, min(180, round(config.ingestion_hours * 60)), step=5)
    threshold = st.sidebar.slider("Maximum age (min)", 30, 300, 150, step=15)
    failure = st.sidebar.slider("Job failure probability", 0.0, .8, .25, step=.05)
    strategies = freshness_strategies(interval, delay, failure, config.seed)
    metrics = {name: freshness_metrics(reads, jobs, threshold) for name, (reads, jobs) in strategies.items()}
    ideal = freshness_replay(interval, 0, source_interval=1, period=interval * 8)
    cards(("Ideal continuous mean", f"{interval / 2:g} min"),
          ("Ideal discrete replay mean", f"{freshness_metrics(*ideal, threshold)['mean_age']:.1f} min"),
          ("Failed-path missing", f"{metrics['Failed jobs']['missing_rate']:.1%}"))
    plot(chart.freshness_chart(strategies, threshold), "Sawtooth event age under five materialization policies")
    st.dataframe(pd.DataFrame(metrics).T, alt="Freshness and materialization metrics for each replay")
    st.caption("Present reads contribute to age and stale metrics. Missing rate uses every simulated read. Failure markers are scheduled cutoffs, and open circles mark publication.")


def surface(config: Config):
    threshold = st.sidebar.select_slider("Freshness threshold (min)", [60, 90, 120, 150, 180, 210, 240], value=120)
    failure = st.sidebar.slider("Surface job failure probability", 0.0, .8, .1, step=.05)
    view = st.segmented_control("Trade-off view", ["Surface", "Contour", "Mean age"], default="Surface") or "Surface"
    grid = grid_for(config.seed, failure)
    plot(chart.surface_chart(grid, threshold, view), "Simulated stale fraction by refresh interval and ingestion delay", zoom=True)
    st.caption("One virtual day per cell. Hover for missingness and approximate jobs per day. Cells with no present reads have no estimated stale fraction.")


def model(config: Config):
    if st.button("Run temporal model experiment", type="primary"):
        try:
            st.session_state["evaluation"] = (config, run_model(config))
        except ValueError as error:
            st.error(str(error))
    result = st.session_state.get("evaluation")
    if not result or result[0] != config:
        st.info("Run the experiment for this data configuration to fit the models and display held-out metrics.")
        return
    summary, scores, context = result[1]
    cards(("Train requests", context["train_rows"]), ("Held-out requests", context["test_rows"]),
          ("Held-out positive rate", f"{context['test_prevalence']:.1%}"))
    plot(chart.model_chart(summary, scores, context), "Held-out ROC and PR, score distributions, metrics, confusion counts and split")
    st.dataframe(summary, hide_index=True, alt="Held-out metrics by feature path")
    st.download_button("Download metrics CSV", summary.to_csv(index=False), "model_metrics.csv", mime="text/csv")
    st.caption("A uses temporally correct features. B learns from a future lookup and is also replayed on valid features. C uses A's fitted model with changed serving transformations. Average precision weights precision by the increments in recall.")


def ttl(config: Config):
    ttl_hours = st.sidebar.slider("Retrieval TTL (hours)", 0, 120, config.ttl_hours)
    target = st.sidebar.slider("Freshness target (hours)", 0, 72, config.freshness_hours)
    entities = dataset_for(config).accounts["entity_id"].head(10).tolist()
    cutoffs = pd.date_range(START - 2 * HOUR, START + 60 * HOUR, periods=25)
    rows = availability(history_for(config), entities, cutoffs, ttl_hours, target)
    metrics = coverage_metrics(rows)
    cards(("Fresh and valid", f"{metrics['valid_coverage']:.1%}"), ("Returned but stale", f"{metrics['stale_rate']:.1%}"),
          ("Expired", f"{metrics['expiration_rate']:.1%}"), ("Other missing", f"{metrics['missing_rate']:.1%}"))
    plot(chart.availability_chart(rows, ttl_hours), "Heatmap of freshness, expiry and missing reasons by customer and cutoff")
    st.dataframe(pd.DataFrame(metrics["status_share"].items(), columns=["Status", "Share"]), hide_index=True,
                 alt="Share of all entity–time requests by status")
    st.caption("Each rate uses all entity–time pairs. A record is fresh up to the smaller of its freshness target and TTL. Age equal to TTL is accepted. The simulation retains history to show expired rows.")


def reuse(config: Config):
    stage = st.sidebar.radio("Contract change", ["Baseline", "Breaking edit", "Versioned migration"])
    view, metrics = chart.dependency_chart(stage)
    cards(("Direct v1 feature groups", metrics["direct_groups"]), ("Transitive v1 consumers", metrics["v1_consumers"]),
          ("Affected consumers", len(metrics["affected_consumers"])))
    plot(view, "Sources, definitions, feature groups and consumer dependencies")
    st.caption("Selected consumers: " + (", ".join(metrics["affected_consumers"]) or "none") + ". Edges point from an upstream requirement to its dependent.")
    st.dataframe(pd.DataFrame([{"Version": version, "Feature": feature, "Meaning": definition.description}
                              for version, values in REGISTRY.items() for feature, definition in values.items()]),
                 hide_index=True, alt="Versioned feature registry definitions")


def retrieval(config: Config):
    data = dataset_for(config)
    entity = st.sidebar.selectbox("Lookup entity", data.accounts["entity_id"])
    day = st.sidebar.slider("Cutoff (days since Jan 1 UTC)", 1, config.days - 1, 6)
    limit = st.sidebar.slider("Retrieval TTL (hours)", 0, 120, config.ttl_hours)
    trace = retrieval_trace(data, history_for(config), entity, START + day * DAY, limit * HOUR)
    cards(("Historical count", show(trace["historical_count_7d"], precision=0)),
          ("Online count", show(trace["online_count_7d"], precision=0)), ("Raw recompute", trace["raw_count_7d"]))
    steps = trace["counts"]
    fig = go.Figure(go.Bar(x=list(steps.values()), y=list(steps), orientation="h", marker_color=chart.BLUE))
    fig.update_yaxes(autorange="reversed")
    plot(chart.style(fig, "Work remaining after each filter", x="Rows or dictionary probes"), "Historical candidate counts versus snapshot probe and raw scan")
    st.caption(f"The online snapshot publishes at {trace['publication']:%d %b %H:%M} UTC, an hour after cutoff. Raw recomputation first checks "
               f"{trace['raw_rows_checked_for_entity']:,} raw table rows for the entity. It then uses the exact cutoff, which can include newer "
               "events than the selected historical snapshot. Counts are work units.")


st.set_page_config(page_title="Feature Stores Lab", layout="wide")
section = st.sidebar.radio("Experiment", list(SECTIONS), key="section")
config = sidebar_config()
st.title("Feature Stores Lab")
st.caption(f"Day 102 · Synthetic transactions · Seed {config.seed}")
st.header(section)
st.write(SECTIONS[section])
{
    "Architecture": architecture, "Point-in-time join": point, "Late arrivals": arrivals, "Training–serving skew": skew,
    "Freshness and materialization": freshness, "Freshness trade-off": surface, "Temporal model evaluation": model,
    "Availability and TTL": ttl, "Feature reuse and versioning": reuse, "Retrieval mechanics": retrieval,
}[section](config)
