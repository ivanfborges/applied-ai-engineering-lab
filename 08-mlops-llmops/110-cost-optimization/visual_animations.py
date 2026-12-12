"""Temporal views of budget decisions, execution paths and cumulative outcomes."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from from_scratch import expected_cascade_cost
from visual_charts import TOKENS, TOKEN_SEGMENTS, TOKEN_STAGES, token_case
from visual_engine import TASK_TYPES, TIERS, cascade_boundary, frontier, metrics
from visual_operations import SCHEDULERS
from visual_render import BLUE, GOLD, INK, MUTED, PALE, RED, TEAL, TIER_COLORS


def playhead(frame, frames, count):
    progress = frame / max(1, frames - 1) * count
    index = min(int(progress), count - 1)
    return index, progress - index


def canvas(title, note, size=(9.6, 5.4)):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.81, bottom=0.13)
    fig.suptitle(title, x=0.09, y=0.975, ha="left", va="top", fontsize=17, fontweight="bold")
    fig.text(0.09, 0.875, note, ha="left", color=MUTED, fontsize=9.5)
    return fig, ax


def flow(ax):
    ax.set(xlim=(0, 10), ylim=(0, 5))
    ax.axis("off")


def nodes(ax, positions, route, phase, color=TEAL, edges=(), radius=0.54):
    route = [key for i, key in enumerate(route) if i == 0 or route[i - 1] != key]
    connected = list(dict.fromkeys([*edges, *zip(route, route[1:])]))
    selected = set(zip(route, route[1:]))
    for left, right in connected:
        start, end = positions[left], positions[right]
        ax.annotate("", xy=end, xytext=start, arrowprops={
            "arrowstyle": "->", "shrinkA": 24, "shrinkB": 24,
            "color": color if (left, right) in selected else "#a3b4c9",
            "lw": 2.0 if (left, right) in selected else 1.0,
        })
    for name, (x, y) in positions.items():
        active = name in route
        box = FancyBboxPatch((x - radius, y - 0.22), 2 * radius, 0.44,
                             boxstyle="round,pad=.035,rounding_size=.08",
                             facecolor="white" if active else "#f3f6fb",
                             edgecolor=color if active else "#cbd5e4", zorder=3)
        ax.add_patch(box)
        ax.text(x, y, name, va="center", ha="center", fontsize=8.5, zorder=4)
    if len(route) > 1:
        index = min(int(phase * (len(route) - 1)), len(route) - 2)
        fraction = phase * (len(route) - 1) - index
        a, b = (np.asarray(positions[key]) for key in route[index:index + 2])
        point = a + fraction * (b - a)
        ax.scatter(*point, color=color, edgecolor="white", s=105, zorder=5)


def token_animation(export, cfg):
    fig, ax = canvas("Where does the token budget go?",
                     "Synthetic document task · Output and reasoning used are billed; unused output reservations are capacity.")
    colors = (BLUE, TEAL, "#7772b7", GOLD, RED, "#ced9e8")
    maximum = TOKENS.sum(axis=1).max()

    def render(frame):
        ax.clear()
        idx, fraction = playhead(frame, export.frames, len(TOKENS))
        first = TOKENS[max(0, idx - 1)]
        counts = np.rint(first + min(1, 2 * fraction) * (TOKENS[idx] - first)).astype(int)
        offset = 0
        for label, value, color in zip(TOKEN_SEGMENTS, counts, colors):
            ax.barh(0, value, left=offset, color=color, label=label, height=0.34)
            offset += value
        inp, reserved = counts[:-1].sum(), counts[-1]
        actual = min(reserved, 340)
        ax.barh(0, actual, left=inp, color="#526580", height=0.19)
        cost, quality = token_case(inp, reserved, cfg)
        ax.set(xlim=(0, maximum * 1.04), ylim=(-1, 0.92), yticks=[], xlabel="Allocated tokens (input + reserved output)")
        ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8)
        ax.text(0, -0.39, f"{TOKEN_STAGES[idx]}  ·  Input {inp:,}  ·  Output {actual:,} / {reserved:,} reserved  ·  Allocated {offset:,}",
                fontsize=11, fontweight="bold")
        ax.text(0, -0.66, f"USD {cost:.5f}  ·  Synthetic quality {quality:.1%}  ·  Reasoning {cfg.models[2].reason_tokens} tokens")

    export.gif("01_token_budgeting.gif", fig, render)


def cache_animation(export):
    fig, ax = canvas("Which work does the cache avoid?",
                     "Conceptual request paths · Teal shows reuse; orange shows a miss or fresh computation.")
    pos = {"Request": (0.72, 2.55), "Response cache": (2.45, 3.62), "Retrieval": (3.45, 2.55),
           "Retrieval cache": (3.45, 1.52), "Prefill": (5.57, 2.55), "Context cache": (5.57, 1.52),
           "Decode": (7.42, 2.55), "Reply": (9.23, 2.55)}
    base = ("Request", "Retrieval", "Prefill", "Decode", "Reply")
    regular = list(zip(base, base[1:]))
    modes = (
        ("No cache", "Search, prefill and generation run for each request.", base),
        ("Exact response", "The same valid key can return the entire stored answer.",
         ("Request", "Response cache", "Reply")),
        ("Semantic response", "A similar candidate can differ in intent or access. Reject unsafe reuse.",
         ("Request", "Response cache", "Retrieval", "Prefill", "Decode", "Reply")),
        ("Prompt/context prefix", "Reuse the approved prefix processing. New output still decodes.",
         ("Request", "Retrieval", "Context cache", "Prefill", "Decode", "Reply")),
        ("Embedding/retrieval", "Reuse search state or results. Prefill and output still run.",
         ("Request", "Retrieval cache", "Prefill", "Decode", "Reply")),
        ("Transformer KV", "Keep keys and values for old positions and append a new pair at the next token.", base),
    )

    def render(frame):
        ax.clear()
        flow(ax)
        idx, phase = playhead(frame, export.frames, len(modes))
        title, note, hit_path = modes[idx]
        reused = phase >= 0.42 and idx in (1, 2, 3, 4, 5)
        miss = {
            1: ("Request", "Response cache", *base[1:]),
            2: hit_path,
            3: ("Request", "Retrieval", "Context cache", *base[2:]),
            4: ("Request", "Retrieval cache", *base[1:]),
        }.get(idx, base)
        active = (("Request", "Response cache", "Reply") if idx == 2 else hit_path) if reused else miss
        if idx == 2:
            note = ("This candidate meets the equivalence checks in the fixture." if reused
                    else "A similar candidate fails the equivalence check. Continue to generation.")
        local_progress = (phase - 0.42) / 0.58 if reused else min(1, phase / 0.42)
        nodes(ax, pos, active, local_progress, TEAL if reused else GOLD, regular, radius=0.68)
        ax.text(0.1, 4.58, title, fontsize=13, fontweight="bold")
        ax.text(0.1, 4.18, note, fontsize=9.5)
        ax.text(0.1, 0.66, "Fresh work / no valid reuse" if not reused else "Later request / eligible reuse",
                color=TEAL if reused else GOLD, fontweight="bold")
        if idx == 5:
            length = 2 + min(4, int(5 * phase))
            for j in range(length):
                ax.text(3.6 + j * 0.76, 0.73, f"K{j+1}, V{j+1}", ha="center", va="center",
                        bbox={"facecolor": PALE if j + 1 < length else "#a9ded3", "edgecolor": "none"})
            ax.text(8.25, 0.73, "New state → next token", fontsize=9)

    export.gif("02_caching_mechanisms.gif", fig, render)


def routing_animation(export, tasks, direct, routed):
    fig, ax = canvas("All premium vs task-aware routing",
                     "Paired synthetic requests · Routing errors mean an adjacent-tier deviation from the fixture policy.")
    count = min(22, len(tasks))
    pos = {"Requests A": (0.9, 3.45), "Premium A": (3.6, 3.45),
           "Requests B": (0.9, 1.67), "Router": (2.18, 1.67),
           "Small": (3.85, 2.28), "Medium": (3.85, 1.67), "Premium": (3.85, 1.04)}

    def render(frame):
        ax.clear()
        flow(ax)
        idx, phase = playhead(frame, export.frames, count)
        tier = routed.tier[idx]
        path_a = ("Requests A", "Premium A") if direct.called[idx] else ("Requests A",)
        path_b = ("Requests B", "Router", TIERS[tier]) if routed.called[idx] else ("Requests B", "Router")
        nodes(ax, {k: pos[k] for k in ("Requests A", "Premium A")}, path_a, phase, RED)
        nodes(ax, {k: v for k, v in pos.items() if k not in ("Requests A", "Premium A")},
              path_b, phase, TIER_COLORS[tier], [("Router", t) for t in TIERS])
        for replay, y in ((direct, 3.66), (routed, 1.94)):
            row = metrics(replay, idx + 1)
            ratio = f'USD {row["per_success"]:.4f}' if row["per_success"] is not None else "undefined"
            ax.text(4.84, y, f'{row["tasks"]} processed  ·  USD {row["cost"]:.3f}  ·  {row["successes"]} successes',
                    fontweight="bold", fontsize=10)
            errors = "n/a" if replay is direct else str(row["routing_errors"])
            ax.text(4.84, y - 0.38, f'S/M/P {"/".join(map(str, row["models"]))}  ·  errors {errors}  ·  mean {row["mean"]:.2f} s')
            ax.text(4.84, y - 0.73, f"{ratio} per successful task")
        ax.text(0.12, 4.43, f"#{tasks.request_id[idx]} {TASK_TYPES[tasks.kind[idx]]}  ·  complexity {tasks.complexity[idx]:.2f}  ·  risk {tasks.risk[idx]:.2f}",
                fontsize=12, fontweight="bold")

    export.gif("03_model_routing.gif", fig, render)


def fallback_animation(export, tasks, result, cfg):
    fig, ax = canvas("A validator decides what happens next",
                     "Synthetic correctness labels let the fixture model missed errors and false rejection.")
    pos = {"Request": (0.67, 2.59), "Small": (2.1, 2.59), "Check": (3.6, 2.59),
           "Premium": (5.15, 1.62), "Final check": (6.72, 1.62), "Return": (8.99, 2.91), "Stop": (8.99, 1.26)}
    candidates = (
        result.validated & result.first_ok & ~result.rejected,
        result.validated & ~result.first_ok & result.rejected,
        result.validated & ~result.first_ok & ~result.rejected,
        result.validated & result.first_ok & result.rejected,
        result.fallback & ~result.premium_ok, result.budget_blocked,
    )
    examples = list(dict.fromkeys(int(np.flatnonzero(mask)[0]) for mask in candidates if mask.any())) or [0]
    outcome_labels = {True: "correct", False: "incorrect"}

    def render(frame):
        ax.clear()
        flow(ax)
        idx, phase = playhead(frame, export.frames, len(examples))
        index = examples[idx]
        called = result.called[index]
        route = ["Request", "Small", "Check"] if called else ["Request"]
        if result.fallback[index]:
            route += ["Premium", "Final check"]
        route += ["Return" if result.delivered[index] else "Stop"]
        nodes(ax, pos, route, phase, TEAL if result.success[index] else GOLD,
              [("Check", "Return"), ("Check", "Premium"), ("Final check", "Return"), ("Final check", "Stop")])
        if called:
            first = outcome_labels[result.first_ok[index]]
            decision = "rejected" if result.rejected[index] else "accepted"
            text = f"Small answer {first} · validator {decision}"
            if result.fallback[index]:
                final_status = "rejected" if result.final_rejected[index] else "accepted"
                text += f" · premium {outcome_labels[result.premium_ok[index]]}, {final_status}"
        else:
            text = "The initial operation exceeds the task budget"
        if called and result.budget_blocked[index]:
            text += " · fallback denied by budget"
        cumulative = result.cost[examples[:idx + 1]].sum()
        ax.text(0.12, 4.41, f"Task #{tasks.request_id[index]}  ·  {text}", fontsize=10.7, fontweight="bold")
        ax.text(0.12, 3.89, f'Detect {cfg.detection:.0%} of errors  ·  Reject {cfg.false_reject:.0%} of correct answers  ·  '
                f'Task success {"yes" if result.success[index] else "no"}', color=MUTED)
        ax.text(0.12, 0.56, f"USD {result.cost[index]:.5f} spent  ·  USD {cfg.cap-result.cost[index]:.5f} remaining  ·  "
                f"USD {cumulative:.5f} cumulative across selected cases")

    export.gif("04_fallback_cascade.gif", fig, render)


def break_even_animation(export, cfg):
    fig, ax = canvas("When does a cascade beat direct premium?",
                     "Analytical fixed-stage model · Every requested fallback runs · Fictional USD")
    x = np.linspace(0, 1, 101)
    cfg_cost = max(0.0001, cfg.validation_cost)

    def render(frame):
        ax.clear()
        progress = frame / max(1, export.frames - 1)
        small = 0.002 + 0.012 * progress
        premium = 0.018 - 0.007 * progress
        val = cfg_cost * (1 + 6 * progress)
        y = np.array([expected_cascade_cost(small, val, premium, q) for q in x])
        boundary = cascade_boundary(small, val, premium)
        ax.plot(x, y, color=BLUE, label="Expected cascade spend")
        ax.axhline(premium, linestyle="--", color=INK, label="Direct premium")
        if 0 < boundary <= 1:
            ax.scatter(boundary, premium, color=TEAL, zorder=3)
            ax.fill_between(x, y, premium, where=x <= boundary, interpolate=True, color=TEAL, alpha=0.24)
            text = f"Break-even fallback probability {boundary:.1%}"
        else:
            text = "No profitable cascade region"
        ax.scatter(progress, expected_cascade_cost(small, val, premium, progress), marker="D", color=GOLD)
        ax.set(xlim=(0, 1), ylim=(0, max(0.038, cfg_cost * 7 + 0.028)), xlabel="Fallback probability", ylabel="USD / task")
        ax.grid()
        ax.legend(loc="upper left", frameon=False, fontsize=9)
        ax.text(0.98, 0.12, text + f"\nSmall {small:.4f}  ·  Validation {val:.4f}  ·  Premium {premium:.4f}",
                transform=ax.transAxes, ha="right", fontsize=10, fontweight="bold")

    export.gif("04_cascade_break_even.gif", fig, render)


def batching_animation(export, schedules):
    fig, ax = canvas("How batching changes waiting and decode",
                     "Dashed wait · solid decode · pale padding · vertical line is simulation time")
    n = len(schedules[0].arrival)
    max_time = max(schedule.end.max() for schedule in schedules)

    def render(frame):
        ax.clear()
        time = max_time * (frame + 1) / export.frames
        ax.set(xlim=(0, max_time * 1.02), ylim=(-0.65, 4.18), yticks=[], xlabel="Simulated seconds since start")
        ax.axvline(time, color=GOLD, lw=1.5)
        for idx, (mode, schedule, color) in enumerate(zip(SCHEDULERS, schedules, (BLUE, TEAL, GOLD, RED))):
            y = 3 - idx
            for j in range(n):
                arr, start, end = schedule.arrival[j], schedule.start[j], schedule.end[j]
                if arr > time:
                    continue
                lane = y - 0.32 + j * 0.060
                ax.plot([arr, min(start, time)], [lane, lane], "--", color=MUTED, lw=0.8)
                if start < time:
                    end_work = start + schedule.work[j]
                    ax.plot([start, min(end_work, time)], [lane, lane], color=color, lw=3, solid_capstyle="butt")
                    if min(end, time) > end_work:
                        ax.plot([end_work, min(end, time)], [lane, lane], color="#c9d6e8", lw=3)
                if end <= time:
                    ax.scatter(end, lane, s=10, color=color)
            r = schedule.metrics(time)
            ax.text(0, y + 0.39, f'{mode}  ·  {r["completed"]}/{n} done  ·  {r["throughput"]:.2f} tasks/s  ·  '
                    f'wait {r["wait"]:.2f} s  ·  mean / P95 {r["mean"]:.2f} / {r["p95"]:.2f} s  ·  '
                    f'{r["utilization"]:.0%} active  ·  USD {r["cost"]:.4f}', fontsize=8.8)
        ax.text(0.99, 0.03, f"Elapsed {time:.1f} s", transform=ax.transAxes, ha="right", color=MUTED)

    export.gif("05_batching_scheduling.gif", fig, render)


def agent_animation(export, traces, cfg):
    fig, ax = canvas("How retries amplify the cost of an agent task",
                     "Two synthetic traces share a scenario seed. Bars show each operation's contribution to accumulated cost.")
    total_events = max(map(len, traces))
    maximum = max(cfg.cap, *(sum(item.cost for item in trace) for trace in traces), 0.001)
    mapping = {"Plan": "Plan", "Retrieval": "Retrieve", "Reason": "Reason", "Validation": "Validate",
               "Premium": "Fallback", "Tool": "Tool", "Final": "Final", "Fallback": "Validate"}
    stages = ("Plan", "Retrieve", "Tool", "Reason", "Validate", "Fallback", "Final", "Stop")
    stage_positions = np.linspace(0.06, 0.94, len(stages))

    def render(frame):
        ax.clear()
        ax.set(xlim=(0, total_events + 0.8), ylim=(-maximum * 0.69, maximum * 1.33),
               xlabel="Operation number", ylabel="Cumulative USD")
        ax.grid(axis="y")
        ax.axhline(cfg.cap, linestyle="--", color=RED, linewidth=1)
        shown, _ = playhead(frame, export.frames, total_events)
        loose, bounded = (trace[:shown + 1] for trace in traces)
        for events, color, shift, label in ((loose, GOLD, -0.16, "Simulation limit"), (bounded, TEAL, 0.16, "Budgeted")):
            cost = np.array([e.cost for e in events])
            base = np.r_[0, cost.cumsum()[:-1]]
            ax.bar(np.arange(1, len(events) + 1) + shift, cost, width=0.29, bottom=base, color=color, label=label)
            offset = -0.20 if color == GOLD else -0.39
            ax.text(0.2, maximum * offset, label + f'  ·  {events[-1].name}  ·  USD {cost.sum():.4f} used'
                    f'  ·  USD {cfg.cap-cost.sum():+.4f} remaining', color=color, fontsize=8.5)
            ax.text(0.2, maximum * (offset - 0.09),
                    f'Input {sum(e.inp for e in events):,}  ·  output {sum(e.out for e in events):,}  ·  '
                    f'reason {sum(e.reason for e in events):,}  ·  {sum(e.model for e in events)} calls  ·  '
                    f'{sum(e.seconds for e in events):.2f} s', fontsize=8.0)
        current = mapping.get(bounded[-1].name.split()[0], "Stop")
        for i, name in enumerate(stages):
            color = "#a9ded3" if name == current else PALE
            ax.text(stage_positions[i], 0.95, name,
                    transform=ax.transAxes, ha="center", fontsize=8.6, bbox={"facecolor": color, "edgecolor": "none"})
            if i < len(stages) - 1:
                ax.annotate("", (stage_positions[i + 1] - .042, .965), (stage_positions[i] + .042, .965),
                            xycoords="axes fraction", arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9})

    export.gif("06_agent_cost_amplification.gif", fig, render)


def policy_animation(export, policies, replays):
    fig, ax = canvas("Cost per task and cost per success",
                     "Each frame compares the same prefix of the workload. Costs include spend on failed tasks.")
    n = len(replays[0].cost)
    labels = [p.name for p in policies]
    y = np.arange(len(labels))
    limit = max((v for result in replays for v in (metrics(result)["per_success"], metrics(result)["per_task"])
                 if v is not None), default=0.01)

    def render(frame):
        ax.clear()
        count = min(n, max(1, round((frame + 1) * n / export.frames)))
        rows = [metrics(result, count) for result in replays]
        costs = [r["per_task"] for r in rows]
        per_success = [r["per_success"] for r in rows]
        limit_now = max(limit, *(v for v in per_success if v is not None), 0.001)
        ax.barh(y - 0.15, costs, height=0.29, label="USD per task", color=BLUE)
        ax.barh(y + 0.15, [x if x is not None else 0 for x in per_success], height=0.29, label="USD per success", color=TEAL)
        ax.set_xscale("symlog", linthresh=0.001)
        ax.set(yticks=y, yticklabels=labels, xlim=(0, limit_now * 1.15),
               xlabel=f"Fictional USD · symlog scale · {count:,} paired tasks")
        ax.tick_params(axis="y", labelsize=8)
        ax.invert_yaxis()
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=8)
        for i, row in enumerate(rows):
            ratio = " · ratio undefined" if row["per_success"] is None else ""
            ax.text(1.025, i + 0.1, f'USD {row["cost"]:.2f} total · '
                    f'{row["successes"]}/{row["failures"]} OK/fail · {row["mean"]:.2f} s{ratio}',
                    fontsize=7.8, transform=ax.get_yaxis_transform())

    fig.subplots_adjust(left=0.22, right=0.67)
    export.gif("07_cost_per_success.gif", fig, render)


def pareto_animation(export, rows):
    fig, ax = canvas("How a Pareto frontier emerges",
                     "Cost and P95 decrease; success increases. The 2D view projects the full three-objective frontier.")
    seen = [r for r in rows if r["per_success"] is not None]
    cost_upper = max((r["per_success"] for r in seen), default=0.01)
    cost_lower = min((r["per_success"] for r in seen), default=0.0)

    def render(frame):
        ax.clear()
        count = max(1, round((frame + 1) * len(rows) / export.frames))
        selected = rows[:count]
        flags = frontier(selected)
        for key, category, color in ((False, "Dominated", "#a5b5cd"), (True, "Pareto efficient", TEAL)):
            points = [r for r, flag in zip(selected, flags) if flag == key and r["per_success"] is not None]
            ax.scatter([p["per_success"] for p in points], [p["quality"] for p in points], s=31 if key else 15,
                       label=category, color=color, alpha=0.75)
        padding = max((cost_upper - cost_lower) * 0.04, 0.0001)
        ax.set(xlim=(max(0, cost_lower - padding), cost_upper + padding), ylim=(0, 1.04),
               xlabel="Fictional USD / successful task", ylabel="Synthetic success rate")
        ax.grid()
        ax.legend(loc="lower right", frameon=False)
        ax.text(0.97, 0.60, f"{count}/{len(rows)} policies explored  ·  {flags.sum()} efficient",
                transform=ax.transAxes, ha="right", fontsize=10, fontweight="bold")

    export.gif("08_pareto_optimization.gif", fig, render)


def architecture_animation(export, tasks, result, cfg):
    fig, ax = canvas("A cost-aware request from API to outcome",
                     "Synthetic execution paths, identity decisions and deadlines · Observability spans every stage.")
    pos = {"API": (0.68, 3.2), "Auth / tenant": (1.94, 3.2), "Budget": (3.2, 3.2),
           "Response cache": (4.61, 3.97), "Retrieval": (4.61, 3.2), "Context cap": (5.88, 3.2),
           "Router": (7.14, 3.2), "Batch queue": (7.14, 3.97),
           "Small": (8.60, 4.02), "Medium": (8.60, 3.21), "Premium": (8.60, 2.43),
           "Validate": (7.02, 2.00), "Fallback": (5.68, 2.00), "Final check": (4.40, 2.00),
           "Escalate / fail": (3.01, 2.00), "Reply": (1.35, 2.0)}
    edges = [("API", "Auth / tenant"), ("Auth / tenant", "Budget"), ("Budget", "Response cache"),
             ("Response cache", "Retrieval"), ("Retrieval", "Context cap"), ("Context cap", "Router"),
             ("Router", "Batch queue"), *[("Router", tier) for tier in TIERS],
             *[(tier, "Validate") for tier in TIERS], ("Validate", "Fallback"), ("Fallback", "Final check")]
    count = min(18, len(tasks))

    def render(frame):
        ax.clear()
        flow(ax)
        idx, phase = playhead(frame, export.frames, count)
        route = ["API", "Auth / tenant"]
        if not result.auth_blocked[idx]:
            route += ["Budget"]
            if result.response_lookup[idx]:
                route += ["Response cache"]
            if result.called[idx]:
                route += ["Retrieval", "Context cap", "Router"]
                if result.batch[idx]:
                    route += ["Batch queue"]
                route += [TIERS[result.tier[idx]]]
                if result.validated[idx]:
                    route += ["Validate"]
                if result.fallback[idx]:
                    route += ["Fallback", "Final check"]
        route += ["Reply" if result.delivered[idx] else "Escalate / fail"]
        nodes(ax, pos, route, phase, TEAL if result.success[idx] else GOLD, edges, radius=0.55)
        row = metrics(result, idx + 1)
        calls = row["calls"]
        tier_counts = row["models"]
        tier_counts[2] += row["fallbacks"]
        utilization = "/".join(f"{v / calls:.0%}" for v in tier_counts) if calls else "—"
        hit_rate = (row["prefix_hits"] + row["response_hits"]) / row["tasks"]
        ax.text(0.10, 4.76, f'#{tasks.request_id[idx]} {TASK_TYPES[tasks.kind[idx]]}  ·  '
                f'risk {tasks.risk[idx]:.2f}  ·  deadline {tasks.deadline[idx]:.2f} s  ·  '
                f'{"offline-eligible" if tasks.offline[idx] else "online"}', fontweight="bold")
        ax.text(0.13, 1.32, f'USD {result.cost[idx]:.5f} current  ·  USD {row["cost"]:.4f} cumulative  ·  '
                f'{hit_rate:.0%} hits/offered  ·  S/M/P call share {utilization}', fontsize=9.5)
        ax.text(0.13, 0.89, f'{row["fallbacks"]/row["tasks"]:.0%} fallback  ·  {row["successes"]} successes  ·  '
                f'{row["mean"]:.2f} s mean  ·  {row["budget_blocks"]} budget denials  ·  '
                f'{int((result.cost[:idx+1] > cfg.cap + 1e-12).sum())} cap violations', fontsize=9.5)
        ax.text(0.13, 0.41, f'{int(result.auth_blocked[:idx+1].sum())} authorization denials  ·  '
                f'{int(result.deadline_blocked[:idx+1].sum())} late responses suppressed', fontsize=9.5)

    export.gif("10_end_to_end_architecture.gif", fig, render)
