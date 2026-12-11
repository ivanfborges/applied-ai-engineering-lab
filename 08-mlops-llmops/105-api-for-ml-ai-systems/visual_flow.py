"""Visual traces for protocol and application boundaries."""

from collections import Counter
from dataclasses import dataclass
import json
from textwrap import fill

import numpy as np
from matplotlib.patches import FancyBboxPatch

from visual_style import (
    BLUE, GRAY, GREEN, MUTED, ORANGE, PANEL, PURPLE, RED, TEXT,
    canvas, figure, reset_canvas, table, time_frames,
)


def text(ax, x, y, label, *, color=TEXT, size=10, **kwargs):
    ax.text(x, y, label, color=color, fontsize=size, **kwargs)


def node(ax, x, y, label, color=GRAY, *, width=0.15, height=0.15, size=9.5, active=False):
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=PANEL, edgecolor=color, linewidth=2.6 if active else 1.15,
    ))
    text(ax, x, y, label, size=size, color=color if active else TEXT, ha="center", va="center",
         weight="bold" if active else "normal")


def arrow(ax, x1, y1, x2, y2, color=GRAY, *, style="-", bend=0, shrink=5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2, "linestyle": style,
                    "shrinkA": shrink, "shrinkB": shrink, "connectionstyle": f"arc3,rad={bend}"},
        zorder=1,
    )


def lifecycle(render):
    stages = (
        "Client", "HTTP\nrequest", "API\nserver", "Routing", "AuthN /\nAuthZ",
        "Schema\nvalidation", "Domain\nvalidation", "Preprocess", "Model check\n& inference",
        "Postprocess", "Serialize\nresponse", "HTTP\nresponse", "Client\nreceives",
    )
    coords = [(x, 0.68) for x in np.linspace(0.08, 0.92, 7)]
    coords.extend((x, 0.39) for x in np.linspace(0.92, 0.22, 6))
    times = [0, 7, 12, 14, 18, 23, 28, 39, 78, 82, 85, 92, 98]
    scenarios = (
        ("200 · successful inference", list(range(13)), GREEN),
        ("422 · invalid feature value", list(range(7)) + [10, 11, 12], RED),
        ("503 · predictor unavailable", list(range(9)) + [10, 11, 12], ORANGE),
    )
    fig, ax = canvas("A prediction request has several gates", "Illustrative trace",
                     "Auth and preprocessing illustrate production boundaries. The model stage checks availability before scoring.")
    frames = [(name, path, tint, index) for name, path, tint in scenarios
              for index in range(len(path)) for _ in range(1 if render.quick else 2)]

    def draw(frame):
        name, path, tint, step = frame
        reset_canvas(ax)
        active = path[step]
        previous = path[step - 1] if step else None
        for i, ((x1, y1), (x2, y2)) in enumerate(zip(coords, coords[1:])):
            if y1 == y2:
                direction = 1 if x2 > x1 else -1
                arrow(ax, x1 + direction * 0.06, y1, x2 - direction * 0.06, y2,
                      tint if previous == i and active == i + 1 else GRAY, shrink=0)
            else:
                arrow(ax, x1, y1 - 0.08, x2, y2 + 0.08,
                      tint if previous == i and active == i + 1 else GRAY, shrink=0)
        if previous is not None and active - previous > 1:
            x1, y1 = coords[previous]
            x2, y2 = coords[active]
            arrow(ax, x1, y1 - 0.09, x2, y2 - 0.09, tint, style="--", bend=-0.28)
        for i, (x, y) in enumerate(coords):
            color = tint if i == active else BLUE if i in path[:step] else GRAY
            node(ax, x, y, stages[i], color, width=0.112, size=8.0, active=i == active)
        clock = times[active]
        if tint != GREEN and active >= 10:
            clock = times[path[-4]] + (active - 9) * 5
        text(ax, 0.01, 0.91, name, color=tint, size=13, weight="bold")
        text(ax, 0.99, 0.91, f"illustrative t = {clock} ms  |  demo-{name[:3]}", color=MUTED, ha="right")
        text(ax, 0.01, 0.10, f"Active stage  /  {stages[active].replace(chr(10), ' ')}", size=13, weight="bold")
        text(ax, 0.99, 0.10, "Dashed arrow = early response", color=MUTED, ha="right")

    render.animate(fig, "api_request_lifecycle.gif", frames, draw, fps=5 if render.quick else 9)


def validation(render, rows, features):
    fig, ax = canvas("Where does the request get rejected?", "ASGI + schema",
                     "Strict HTTP results come from FastAPI. Permissive mode only toggles Pydantic coercion.")
    frames = [(row, step) for row in rows for step in range(5) for _ in range(1 if render.quick else 2)]

    def draw(frame):
        row, step = frame
        reset_canvas(ax)
        text(ax, 0.02, 0.92, row["scenario"], size=15, weight="bold")
        payload = json.dumps(row["payload"], ensure_ascii=False, indent=2)
        text(ax, 0.025, 0.76, payload, family="monospace", size=11, va="top", color=BLUE)
        labels = list(features)
        labels.append("Unexpected fields")
        for index, field in enumerate(labels):
            ypos = 0.77 - index * 0.15
            unknown = [key for key in row["fields"] if key not in features]
            if field == "Unexpected fields":
                check = "extra_forbidden" if unknown else "Accepted"
                rule = "extra keys forbidden"
            else:
                check, rule = row["fields"][field], features[field]
            exposed = index <= step
            tint = GREEN if exposed and check == "Accepted" else RED if exposed else GRAY
            text(ax, 0.49, ypos, f"{'→' if index == step else '·'} {field}", color=tint, weight="bold")
            text(ax, 0.49, ypos - 0.055, rule, color=MUTED, size=9)
            text(ax, 0.99, ypos, check.replace("_", " ") if exposed else "pending", color=tint, ha="right", size=9)
        if step == 4:
            status = row["observed"]
            code = row["response"].get("error", {}).get("code", row["response"].get("prediction", ""))
            flags = ("reaches scorer" if row["inference_attempted"] else "stops before scoring")
            coercion = "accepts" if row["permissive_accepted"] else "rejects"
            text(ax, 0.025, 0.12, f"HTTP {status}  /  {code}  /  {flags}", color=GREEN if status == 200 else RED,
                 size=11, weight="bold")
            text(ax, 0.025, 0.04, f"Direct permissive schema {coercion} this JSON object.", color=MUTED)

    render.animate(fig, "request_validation.gif", frames, draw, fps=4 if render.quick else 8)
    table_rows = [
        [r["scenario"], str(r["expected"]), str(r["observed"]),
         "Yes" if r["inference_attempted"] else "No", "Accept" if r["permissive_accepted"] else "Reject",
         r["response"].get("error", {}).get("code", "Typed prediction")]
        for r in rows
    ]
    table(render, "contract_test_matrix.png", "One contract, six synthetic requests", "Observed ASGI",
          "Permissive applies to Pydantic alone. A valid structure cannot establish correct units or a reliable score.",
          ["Scenario", "Expected", "Observed", "Scored?", "Permissive", "Result"],
          table_rows, [0.21, 0.11, 0.11, 0.1, 0.14, 0.21])


def failures(render, rows):
    fig, ax = canvas("Failures have different points of origin", "Observed ASGI + concepts",
                     "Retry eligibility depends on time budget and effect safety, even with the same status.")
    stages = ("Client", "Gateway", "Validation", "Model ready?", "Inference", "Response")
    xvalues = np.linspace(0.075, 0.925, len(stages))
    sources = {200: 5, 422: 2, 429: 1, 500: 4, 503: 3, 504: 1}
    frames = [(row, index) for row in rows for index in range(sources[row["expected"]] + 2)
              for _ in range(1 if render.quick else 2)]

    def draw(frame):
        row, step = frame
        reset_canvas(ax)
        origin_index = sources[row["expected"]]
        arrived = step > origin_index
        tint = GREEN if row["status"] == 200 else ORANGE if row["retry"] == "Conditional" else RED
        for left, right in zip(xvalues, xvalues[1:]):
            arrow(ax, left + 0.07, 0.53, right - 0.07, 0.53, shrink=0)
        for index, (x, label) in enumerate(zip(xvalues, stages)):
            active = index == min(step, origin_index)
            node(ax, x, 0.53, label, tint if active else BLUE if index < step else GRAY,
                 width=0.135, active=active)
        text(ax, 0.02, 0.92, row["evidence"], color=BLUE, weight="bold")
        text(ax, 0.98, 0.92, f"Origin  /  {row['origin']}", color=MUTED, ha="right")
        if arrived:
            arrow(ax, xvalues[origin_index], 0.42, xvalues[0], 0.42, tint, bend=-0.15)
            text(ax, 0.02, 0.25, f"HTTP {row['status']}  {row['code']}", color=tint, size=14, weight="bold")
            text(ax, 0.98, 0.25, f"Inference: {row['inference']}  ·  Retry: {row['retry']}", ha="right", size=10)
            text(ax, 0.02, 0.08, row["client"], color=MUTED, size=11)

    render.animate(fig, "api_failure_propagation.gif", frames, draw, fps=4 if render.quick else 8)
    table_rows = [
        [str(r["status"]), r["evidence"], fill(r["origin"], 17), r["code"],
         fill(r["inference"], 12), r["retry"], fill(r["client"], 28)]
        for r in rows
    ]
    table(render, "http_error_decision_matrix.png", "How should the client react?", "Observed ASGI + concepts",
          "429 and 504 are illustrations. An upstream timeout can leave the execution outcome unknown.",
          ["HTTP", "Evidence", "Origin", "Error code", "Inference", "Retry", "Client behavior"],
          table_rows, [0.055, 0.115, 0.14, 0.16, 0.10, 0.10, 0.23])


def protocols(render):
    fig, ax = canvas("One inference call, two wire contracts", "Conceptual",
                     "Serialization and transport shape integrations. This animation contains no timing or size measurements.")
    http = ("Build JSON\nbody", "HTTP\nrequest", "Decode JSON", "Execute\ninference", "JSON\nresponse")
    rpc = ("Encode\nProtobuf", "Generated\nclient stub", "RPC over\nHTTP/2", "Execute\nRPC", "Protobuf\nresponse")
    xvalues = np.linspace(0.095, 0.905, 5)

    def draw(step):
        reset_canvas(ax)
        for y, label, chain, color in ((0.65, "REST-style HTTP", http, BLUE), (0.28, "Native gRPC", rpc, PURPLE)):
            text(ax, 0.02, y + 0.165, label, color=color, size=13, weight="bold")
            for left, right in zip(xvalues, xvalues[1:]):
                arrow(ax, left + 0.08, y, right - 0.08, y, shrink=0)
            for index, (x, box) in enumerate(zip(xvalues, chain)):
                node(ax, x, y, box, color if step >= index else GRAY, active=index == step)
            text(ax, xvalues[step], y - 0.14, f"Stage {step + 1} of 5", ha="center", color=MUTED, size=9)

    frames = [step for step in range(5) for _ in range(3 if render.quick else 5)]
    render.animate(fig, "rest_vs_grpc.gif", frames, draw, fps=5)

    fig, ax = canvas("Four gRPC message patterns", "Conceptual",
                     "Each arrow is one message. Streaming describes message direction, with flow control omitted.")
    patterns = (
        ("Unary", (1, -1)),
        ("Server streaming", (1, -1, -1, -1)),
        ("Client streaming", (1, 1, 1, -1)),
        ("Bidirectional", (1, -1, 1, 1, -1, -1)),
    )

    def messages(frame):
        name, directions, step = frame
        reset_canvas(ax)
        text(ax, 0.50, 0.95, name, ha="center", weight="bold", size=15)
        for x, label in ((0.18, "Client stub"), (0.82, "Server")):
            node(ax, x, 0.79, label, BLUE)
            ax.plot([x, x], [0.11, 0.70], "--", color=GRAY, linewidth=1)
        for index, direction in enumerate(directions[:step]):
            y = 0.66 - index * 0.102
            x1, x2 = (0.18, 0.82) if direction == 1 else (0.82, 0.18)
            color = BLUE if direction == 1 else GREEN
            arrow(ax, x1, y, x2, y, color)
            text(ax, 0.50, y + 0.026, f"{index + 1}. {'Request' if direction == 1 else 'Response'}",
                 color=color, ha="center", size=9)

    render.animate(fig, "grpc_streaming_patterns.gif",
                   [(name, seq, step) for name, seq in patterns for step in range(1, len(seq) + 1)
                    for _ in range(2 if render.quick else 3)], messages, fps=5)


@dataclass(frozen=True)
class Job:
    id: int
    submitted: float
    started: float | None
    ended: float
    worker: int | None
    terminal: str

    def state(self, time):
        if time < self.submitted:
            return "Pending submission"
        if time >= self.ended:
            return self.terminal
        if self.started is None or time < self.started:
            return "Queued"
        return "Running"


def simulate_jobs(seed):
    """Two FCFS workers, synthetic service times and scripted failure/cancellation."""
    rng = np.random.default_rng(seed)
    availability = [0.0, 0.0]
    jobs = []
    for index, submitted in enumerate((0.0, 0.22, 0.4, 0.55, 1.1, 1.45, 1.8)):
        worker = int(np.argmin(availability))
        start = max(submitted, availability[worker])
        if index == 3:
            jobs.append(Job(index + 1, submitted, None, min(start, submitted + 0.2), None, "Cancelled"))
            continue
        end = start + float(rng.uniform(0.78, 1.44))
        availability[worker] = end
        jobs.append(Job(index + 1, submitted, start, end, worker, "Failed" if index == 4 else "Succeeded"))
    return jobs


def jobs_visual(render, jobs):
    fig, ax = canvas("Document AI jobs outlive the HTTP request", "Conceptual simulation",
                     "Acceptance yields HTTP 202 and a job ID. Workers report the eventual outcome through storage.",
                     size=(10.6, 5.7))
    chain = (
        ("Client", 0.075), ("API\ngateway", 0.245), ("FastAPI", 0.415),
        ("Durable\nqueue", 0.585), ("Workers\nA / B", 0.755), ("OCR + LLM", 0.925),
    )
    colors = {"Queued": ORANGE, "Running": PURPLE, "Succeeded": GREEN, "Failed": RED, "Cancelled": GRAY}
    end = max(job.ended for job in jobs)

    def draw(time):
        reset_canvas(ax)
        states = Counter(job.state(time) for job in jobs)
        for (_, x1), (_, x2) in zip(chain, chain[1:]):
            arrow(ax, x1 + 0.072, 0.66, x2 - 0.072, 0.66, BLUE, shrink=0)
        for label, x in chain:
            node(ax, x, 0.66, label, PURPLE if x > 0.7 else BLUE, width=0.13, height=0.115)
        node(ax, 0.415, 0.42, "Job storage", BLUE, width=0.14, height=0.10)
        node(ax, 0.755, 0.42, "Result storage", GREEN, width=0.14, height=0.10)
        arrow(ax, 0.415, 0.59, 0.415, 0.478, BLUE)
        arrow(ax, 0.925, 0.59, 0.755, 0.478, GREEN)
        arrow(ax, 0.678, 0.42, 0.497, 0.42, GREEN)
        text(ax, 0.03, 0.88, f"Simulated time  {time:0.2f} s", weight="bold", size=13)
        text(ax, 0.97, 0.88,
             f"Queued {states['Queued']}  ·  Active {states['Running']}  ·  Succeeded {states['Succeeded']}  ·  Failed {states['Failed']}",
             ha="right", color=MUTED)
        text(ax, 0.02, 0.39, "Poll /jobs/{id}\nOptional webhook", color=MUTED)
        for index, job in enumerate(jobs):
            state = job.state(time)
            if state != "Pending submission":
                node(ax, 0.07 + index * 0.142, 0.20, f"Job {job.id}\n{state}", colors[state],
                     width=0.119, height=0.10, size=8.5, active=state == "Running")
        text(ax, 0.02, 0.04, "HTTP 202 at submission", color=BLUE, weight="bold")
        text(ax, 0.98, 0.04, "Synchronous client waits until terminal outcome", color=MUTED, ha="right")

    render.animate(fig, "async_ai_job_processing.gif", time_frames(end * 1.1, render.quick), draw)

    fig, ax = canvas("A job has explicit terminal states", "Conceptual",
                     "The example cancels a queued job. Running cancellation would need a cooperative worker contract.")
    for label, x, y, tint in (
        ("Queued", 0.14, 0.56, ORANGE), ("Running", 0.49, 0.56, PURPLE),
        ("Succeeded", 0.83, 0.73, GREEN), ("Failed", 0.83, 0.44, RED), ("Cancelled", 0.49, 0.23, GRAY),
    ):
        node(ax, x, y, label, tint, width=0.18)
    for x1, y1, x2, y2 in ((0.24, 0.56, 0.39, 0.56), (0.59, 0.59, 0.73, 0.72),
                           (0.59, 0.53, 0.73, 0.45), (0.23, 0.49, 0.39, 0.24)):
        arrow(ax, x1, y1, x2, y2)
    render.finish(fig, "job_state_transitions.png", layout=False)
    fig, axs = figure("Job acceptance and completion occupy separate clocks", "Synthetic",
                      "Dots mark async HTTP 202. Diamonds mark the terminal outcome a synchronous caller would wait for.")
    ax = axs[0, 0]
    for job in jobs:
        started = job.ended if job.started is None else job.started
        ax.barh(job.id, started - job.submitted, left=job.submitted, height=0.45, color=ORANGE)
        ax.barh(job.id, job.ended - started, left=started, height=0.45, color=PURPLE)
        ax.plot(job.submitted, job.id, "o", color=BLUE, markersize=5)
        ax.plot(job.ended, job.id, "D", color=colors[job.terminal], markersize=5)
        text(ax, job.ended + 0.06, job.id, job.terminal, va="center", size=8.5)
    ax.set(xlabel="Simulated time (s)", ylabel="Job", yticks=[job.id for job in jobs], xlim=(0, end + 0.75))
    ax.invert_yaxis()
    render.finish(fig, "job_processing_timeline.png")


def production_patterns(render, readiness):
    animations = (
        (
            "api_versioning.gif", "Compatibility has two client–server directions", "Conceptual",
            "An optional field preserves old requests on a new server. A strict old server can reject new payloads.",
            (
                ("Old client → new server", ("Old payload", "Optional field\nomitted", "Accepted"), GREEN),
                ("New client → old server", ("New payload", "Unknown field\non strict v1", "Rejected"), RED),
                ("Same schema, changed meaning", ("Monthly BRL", "Annual BRL\nunder same name", "Semantic break"), ORANGE),
            ),
        ),
        (
            "idempotency.gif", "A lost response leaves the client uncertain", "Conceptual",
            "A scoped key and atomic persisted outcome bind retries to one operation. A request ID only correlates.",
            (
                ("Original submission", ("Job created", "Outcome stored", "Response lost"), ORANGE),
                ("Retry without idempotency", ("Request repeats", "New job created", "Duplicate effect"), RED),
                ("Retry with the same scoped key", ("Verify key +\npayload", "Read stored\noutcome", "Reuse job ID"), GREEN),
            ),
        ),
        (
            "liveness_vs_readiness.gif", "The process can live while inference is unavailable", "Observed ASGI",
            "The absent predictor is a separate local app instance. The restored state replays the ready fixture.",
            tuple(
                (
                    row["state"] if index < 2 else "Ready fixture replay",
                    (f"Liveness\nHTTP {row['liveness']}", f"Readiness\nHTTP {row['readiness']}",
                     f"Prediction\nHTTP {row['prediction']}"),
                    GREEN if row["readiness"] == 200 else ORANGE,
                )
                for index, row in enumerate([*readiness, readiness[0]])
            ),
        ),
    )
    for filename, title, evidence, caption, states in animations:
        fig, ax = canvas(title, evidence, caption)

        def draw(frame):
            label, chain, tint, step = frame
            reset_canvas(ax)
            text(ax, 0.03, 0.81, label, size=15, weight="bold")
            xvalues = (0.19, 0.50, 0.81)
            for left, right in zip(xvalues, xvalues[1:]):
                arrow(ax, left + 0.12, 0.46, right - 0.12, 0.46, BLUE)
            for index, (x, item) in enumerate(zip(xvalues, chain)):
                color = tint if index == step else BLUE if index < step else GRAY
                if filename == "liveness_vs_readiness.gif" and index <= step:
                    color = GREEN if "200" in item else ORANGE
                node(ax, x, 0.46, item, color, width=0.22, height=0.18, size=11, active=index == step)
            text(ax, 0.50, 0.13, f"Stage {step + 1} of 3", ha="center", color=MUTED)

        frames = [(label, chain, tint, step) for label, chain, tint in states for step in range(3)
                  for _ in range(2 if render.quick else 4)]
        render.animate(fig, filename, frames, draw, fps=5)
