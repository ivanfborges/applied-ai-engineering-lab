"""Bounded Matplotlib/Pillow exports and offline explorers for thirteen questions."""

from __future__ import annotations

import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

import visual_core as core
from from_scratch import exact_l2, neighbor_recall, normalize_rows
from visual_html import json_default, page


C = core.COLORS
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.facecolor": "#f3f6fa",
                     "axes.facecolor": "white", "savefig.facecolor": "#f3f6fa"})


def csv_file(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def png(folder, name, fig):
    fig.savefig(folder / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def gif(folder, name, draw, frames, fps=4, width=11, height=5.5, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(width, height), squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(bottom=.16, top=.83, wspace=.32)
    fig.text(.02, .025, "Synthetic educational data · counters describe the shown algorithm · author review required",
             fontsize=9, color="#475569")

    def update(frame):
        for ax in axes:
            ax.clear()
        draw(fig, axes, frame)
    animation = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, repeat=True)
    animation.save(folder / name, writer=PillowWriter(fps=fps), dpi=85)
    plt.close(fig)


def points(ax, x, query=None, ids=(), evaluated=(), title="", colors=None):
    ax.scatter(x[:, 0], x[:, 1], c=C["unvisited"] if colors is None else colors, s=28, alpha=.7, label="Stored vectors")
    if len(evaluated):
        ax.scatter(x[evaluated, 0], x[evaluated, 1], c=C["evaluated"], s=38, label="Evaluated")
    if len(ids):
        ids = np.asarray(ids, dtype=int)
        ids = ids[ids >= 0]
        ax.scatter(x[ids, 0], x[ids, 1], c=C["result"], s=70, edgecolors="black", label="Retrieved")
    if query is not None:
        ax.scatter(*query[:2], c=C["query"], marker="*", s=210, edgecolors="black", label="Query", zorder=6)
    ax.set(xlabel="x", ylabel="y", title=title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=8)


def space(folder, seed, n, fps, quick):
    x, labels, centers = core.semantic_space(max(50, min(n, 200)), seed)
    page(folder / "01_vector_space_3d.html", "space", "01 · Explore the synthetic vector space",
         "Named Gaussian groups are geometric illustrations, not learned semantic embeddings. Change query coordinates, metric, normalization and k; rankings are recomputed locally in 3D.",
         {"vectors": x, "labels": labels, "centers": centers, "domains": core.DOMAINS})
    positions = [centers[i] * (1 - t) + centers[(i + 1) % 5] * t for i in range(5) for t in np.linspace(0, 1, 4 if quick else 8)]

    def draw(fig, axes, frame):
        q = positions[frame]
        ids, values = core.metric_ranking(x, q, 5)
        points(axes[0], x, q, ids, title="x/y view; retrieval uses all three coordinates", colors=labels)
        for item in ids:
            axes[0].plot([q[0], x[item, 0]], [q[1], x[item, 1]], color=C["result"], alpha=.5)
        axes[1].axis("off")
        text = "3D EUCLIDEAN TOP-5\n\n" + "\n".join(f"{i+1}. ID {item:3d}  distance={values[i]:.3f}" for i, item in enumerate(ids))
        axes[1].text(.05, .9, text, va="top", fontsize=13, linespacing=1.7)
        fig.suptitle(f"Query moves between named synthetic clusters · frame {frame+1}/{len(positions)}")
    gif(folder, "01_vector_space_animation.gif", draw, range(len(positions)), fps, panels=2)


def metrics(folder, seed, n, fps, quick):
    counterexample = [[3., .1], [.6, 0], [1., .5]]
    page(folder / "02_similarity_metrics_interactive.html", "metrics", "02 · Direction, magnitude and normalization",
         "Move angle and positive magnitude independently. The fixed three-candidate counterexample below compares rankings before and after normalizing both operands.", {"counterexample": counterexample})
    states = core.metric_trace(8 if quick else 14)

    def draw(fig, axes, frame):
        state = states[frame]
        angle, magnitude = state["angle"], state["magnitude"]
        q, v = np.array([1., 0]), state["vector"]
        ax = axes[0]
        ax.quiver([0, 0], [0, 0], [1, v[0]], [0, v[1]], angles="xy", scale_units="xy", scale=1,
                  color=[C["evaluated"], C["query"]], width=.012)
        ax.plot([1, v[0]], [0, v[1]], "--", color=C["rejected"], label="Euclidean separation")
        if state["phase"] == "normalization":
            direction = core.normalize_rows([v])[0]
            ax.scatter(*direction, facecolors="none", edgecolors=C["result"], s=130, label="Unit-length target")
        ax.set(xlim=(-2.4, 2.4), ylim=(-.4, 2.4), xlabel="x", ylabel="y", title=f"A=(1,0) · phase: {state['phase']}")
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
        axes[1].axis("off")
        axes[1].text(0, .9, f"Angle = {np.degrees(angle):.1f}°\n|B| = {magnitude:.3f}\n\ncosine = cos(angle) = {np.cos(angle):.4f}\ndot = |B| cos(angle) = {v[0]:.4f}\nL2 = |A − B| = {np.linalg.norm(q-v):.4f}\n\nAfter normalizing B:\ndot = cosine = {np.cos(angle):.4f}\nsquared L2 = 2 − 2 cosine\n                  = {2-2*np.cos(angle):.4f}", va="top", fontsize=12, linespacing=1.6)
        fig.suptitle("Angle → positive scaling → radial normalization; the last phase reaches unit length")
    gif(folder, "02_similarity_metrics.gif", draw, range(len(states)), fps, panels=2)
    angle = np.linspace(0, np.pi, 100)
    a, b = np.cos(angle), np.sin(angle)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(a, (a - 1) ** 2 + b ** 2, label="Computed squared L2", linewidth=3)
    ax.plot(a, 2 - 2 * a, "--", label="2 − 2 cosine")
    ax.set(xlabel="Cosine similarity (unit vectors)", ylabel="Squared Euclidean distance", title="Unit norms give equivalent rankings, apart from ties")
    ax.legend()
    png(folder, "02_normalization_equivalence.png", fig)


def exact(folder, seed, n, fps, quick):
    x = np.random.default_rng(seed).normal(size=(16 if quick else 28, 2))
    q = np.array([.8, -.3])
    frames = core.exact_trace(x, q, 3)

    def draw(fig, axes, frame):
        state = frames[frame]
        points(axes[0], x, q, state["ids"], state["evaluated"], "Current best three candidates")
        if state["current"] >= 0:
            axes[0].plot([q[0], x[state["current"], 0]], [q[1], x[state["current"], 1]], color=C["rejected"], linewidth=2)
        axes[1].axis("off")
        axes[1].text(.03, .9, f"Total vectors: {len(x)}\nEvaluated: {state['calculations']}\nRemaining: {state['remaining']}\nDistance calculations: {state['calculations']}\n\nCurrent top-k IDs: {state['ids']}\nBest distance: {state['best_distance'] if state['best_distance'] is None else round(state['best_distance'],4)}\n\nEvery vector must be evaluated.\nTies use ascending row ID.", va="top", fontsize=12, linespacing=1.6)
        fig.suptitle("Exhaustive search · sequential distance evaluation and candidate replacement")
    gif(folder, "03_exact_knn_search.gif", draw, range(len(frames)), fps, panels=2)


def graph_data(seed=79):
    x = core.semantic_space(36, seed)[0][:, :2]
    q = np.array([2.4, 2.5])
    _, truth = exact_l2(x, [q], 3)
    runs = {str(ef): core.graph_trace(x, q, 3, ef) for ef in (3, 12)}
    return {"vectors": x, "query": q, "runs": runs, "truth": truth[0]}


def draw_graph(ax, data, run, state):
    x, q = data["vectors"], data["query"]
    layer = state["layer"]
    for i, neighbors in run["layers"][layer].items():
        for j in neighbors:
            if i < j:
                ax.plot(x[[i, j], 0], x[[i, j], 1], color="#d9dfe8", linewidth=.7, zorder=0)
    points(ax, x, q, state["candidates"], state["evaluated"],
           f"Layer {layer} · unique distances={state['calculations']}")
    for i, j in state["edges"][-5:]:
        ax.plot(x[[i, j], 0], x[[i, j], 1], color=C["query"], linewidth=2)
    if state["rejected"]:
        ids = state["rejected"]
        ax.scatter(x[ids, 0], x[ids, 1], marker="x", c=C["rejected"], s=90, label="Rejected")
    ax.scatter(*x[state["current"]], marker="s", facecolors="none", edgecolors="black", s=160)
    ax.scatter(x[data["truth"], 0], x[data["truth"], 1], facecolors="none", edgecolors="black", s=130)


def hnsw(folder, seed, n, fps, quick):
    data = graph_data(seed)
    page(folder / "04_hnsw_layers_3d.html", "graph", "04 · A hierarchical graph search trace",
         "HNSW-inspired simulation: nested kNN layers plus chain edges, greedy upper descent and bounded best-first base exploration. It is not a reconstruction of FAISS internals. Green candidates, blue evaluated, red discarded; hollow black rings mark exact neighbors in the GIFs.", data)
    count = 24 if quick else 40

    def draw(fig, axes, frame):
        run = data["runs"]["12"]
        step = round(frame * (len(run["frames"]) - 1) / (count - 1))
        state = run["frames"][step]
        draw_graph(axes[0], data, run, state)
        axes[1].axis("off")
        axes[1].text(.03, .9, f"Recorded step {step+1}/{len(run['frames'])}\nCurrent node: {state['current']}\nLayer: {state['layer']}\nDistance calculations: {state['calculations']}\nBounded base candidate set: ef=12\n\nFinal approximate: {run['ids']}\nExact: {data['truth'].tolist()}\n\nM: graph connectivity control\nefConstruction: build search breadth\nefSearch: query breadth\n\nHere construction is simplified.\nUse real FAISS for measurements.", va="top", fontsize=11, linespacing=1.5)
        fig.suptitle("HNSW-inspired search · selected recorded steps; HTML exposes every step")
    gif(folder, "04_hnsw_traversal.gif", draw, range(count), fps, panels=2)

    def breadth(fig, axes, frame):
        for ax, ef in zip(axes, ("3", "12")):
            run = data["runs"][ef]
            step = round(frame * (len(run["frames"]) - 1) / (count - 1))
            draw_graph(ax, data, run, run["frames"][step])
            recall = len(set(run["ids"]) & set(data["truth"])) / 3
            ax.set_title(f"ef={ef} · final recall={recall:.2f}\n{run['frames'][step]['calculations']} unique distances")
        fig.suptitle("Narrow versus broad exploration · same graph, query and squared L2")
    gif(folder, "04_hnsw_search_breadth.gif", breadth, range(count), fps, panels=2)


def ivf_data(seed=79, n=96):
    x = core.semantic_space(n, seed)[0][:, :2]
    model = core.lloyd_trace(x, 4, seed)
    boundary, bquery = core.boundary_fixture()
    return model, {"clustered": {**{key: model[key] for key in ("vectors", "centers", "labels")}, "query": [1.1, .7], "k": 5},
                   "boundary": {**boundary, "query": bquery, "k": 1}}


def ivf(folder, seed, n, fps, quick):
    model, data = ivf_data(seed, min(128, max(40, n)))
    page(folder / "05_ivf_nprobe_interactive.html", "ivf", "05 · Probe inverted lists",
         "Select partitions by centroid distance, then compute exact candidate distances. The adjacent-partition fixture deliberately misses ID 2 with one probe; all uncompressed partitions recover exact search.", data)
    frames = model["frames"]

    def construction(fig, axes, frame):
        state = frames[frame]
        points(axes[0], model["vectors"], colors=state["labels"], title=state["stage"])
        axes[0].scatter(state["centers"][:, 0], state["centers"][:, 1], c=C["structure"], marker="X", s=180)
        axes[1].axis("off")
        text = f"Lloyd iteration {state['step']}\nActual assignment/update trace\n\nInverted-list membership\n" + "\n".join(f"List {i}: {int(np.sum(state['labels']==i))} vectors" for i in range(4))
        axes[1].text(.03, .9, text, va="top", fontsize=12, linespacing=1.6)
        fig.suptitle("IVF construction · centroid placement, assignment, updates and inverted lists")
    gif(folder, "05_ivf_index_construction.gif", construction, range(len(frames)), fps, panels=2)

    def query(fig, axes, frame):
        probes = frame % 4 + 1
        fixture = data["clustered"]
        state = core.ivf_probe(model, fixture["query"], 5, probes)
        points(axes[0], model["vectors"], fixture["query"], state["ids"], state["candidates"],
               f"nprobe={probes}/4 · neighbor recall={state['recall']:.3f}")
        axes[0].scatter(model["centers"][state["selected"], 0], model["centers"][state["selected"], 1], c=C["structure"], marker="X", s=180)
        boundary = data["boundary"]
        bstate = core.ivf_probe(boundary, boundary["query"], 1, min(probes, 2))
        points(axes[1], boundary["vectors"], boundary["query"], bstate["ids"], bstate["candidates"],
               f"Boundary control: {min(probes,2)} probe(s), recall={bstate['recall']:.1f}")
        for item, point in enumerate(boundary["vectors"]):
            axes[1].annotate(str(item), point, xytext=(0, 10), textcoords="offset points")
        fig.suptitle(f"IVF search · {state['centroid_calculations']} centroid + {state['vector_calculations']} vector distances; coverage ≠ recall")
    gif(folder, "05_ivf_query_search.gif", query, list(range(4)) * 2, max(1, fps // 2), panels=2)


def pq_data(seed=79, n=192):
    rng = np.random.default_rng(seed)
    training, vectors, queries = rng.normal(size=(3, max(256, n), 8))
    vectors, queries = vectors[:n], queries[:20]
    _, truth = exact_l2(vectors, queries, 5)
    configs, books_by_config = [], []
    for m in (2, 4):
        for words in (4, 16):
            books = core.fit_pq(training, m, words, seed)
            codes = core.pq_encode(vectors, books)
            reconstructed = core.pq_decode(codes, books)
            _, result = exact_l2(reconstructed, queries, 5)
            size = core.storage_bytes(n, 8, "pq", subvectors=m, codewords=words)
            configs.append({"m": m, "codewords": words, "codes": codes, "reconstructed": reconstructed,
                            "mse": float(np.mean((vectors - reconstructed) ** 2)),
                            "recall": neighbor_recall(truth, result), "raw_bytes": n * 8 * 4,
                            "code_bytes": size["payload"], "book_bytes": size["codebooks"],
                            "exact_first_query_ids":truth[0],"quantized_first_query_ids":result[0]})
            books_by_config.append(books)
    return {"training":training,"vectors": vectors, "queries": queries, "configs": configs, "dimension": 8}, books_by_config


def pq(folder, seed, n, fps, quick):
    data, books = pq_data(seed, min(256, max(64, n)))
    page(folder / "06_quantization_reconstruction.html", "pq", "06 · Quantize, reconstruct and retrieve",
         "Four codebook/subvector configurations trained on separate synthetic vectors. The display shows two of eight dimensions; reconstruction errors and query rankings use all eight. Packed code-size calculations are separate from Python array allocation.", data)
    csv_file(folder / "06_pq_results.csv", [{k: v for k, v in config.items() if k not in ("codes", "reconstructed", "exact_first_query_ids", "quantized_first_query_ids")} for config in data["configs"]])
    config = data["configs"][-1]
    vectors = data["vectors"]
    training_block=data["training"][:,:2]
    training_limits=(1,2,3,5,10,50)
    training_states=[KMeans(16,n_init=1,max_iter=limit,random_state=seed).fit(training_block).cluster_centers_ for limit in training_limits]
    np.testing.assert_allclose(training_states[-1],books[-1][0])
    stages = ["Original float32 vector", "Split into four subvectors", "Codebooks trained on independent vectors",
              "Assign nearest codeword IDs", "Store packed code identifiers", "Decode codeword centroids", "Measure reconstruction error"]

    def draw(fig, axes, frame):
        item = (frame // 7) % 3
        stage = frame % 7
        original, reconstruction = vectors[item], config["reconstructed"][item]
        positions = np.arange(8)
        axes[0].bar(positions - .18, original, .36, color=C["evaluated"], label="Original")
        if stage >= 5:
            axes[0].bar(positions + .18, reconstruction, .36, color=C["rejected"], label="Reconstructed")
        for boundary in (1.5, 3.5, 5.5):
            axes[0].axvline(boundary, color=C["structure"], linestyle="--")
        axes[0].set(xlabel="Vector component", ylabel="Value", title=f"Vector ID {item} · 8 dimensions / 4 subvectors")
        axes[0].legend()
        training_step=round(frame*(len(training_states)-1)/20)
        axes[1].scatter(training_block[:,0],training_block[:,1],color=C["unvisited"],s=12,alpha=.5)
        centers=training_states[training_step]
        axes[1].scatter(centers[:,0],centers[:,1],color=C["structure"],marker="X",s=90)
        axes[1].set(xlabel="Subvector component 1",ylabel="Subvector component 2",
                    title=f"First codebook: actual KMeans\nmax_iter={training_limits[training_step]}, same initialization seed")
        axes[2].axis("off")
        codes = config["codes"][item].tolist()
        error = np.mean((original-reconstruction)**2)
        axes[2].text(.02, .92, f"{stages[stage]}\n\nCodeword IDs: {codes if stage>=3 else 'not assigned yet'}\nCodebook: 16 choices per subvector\nPacked code: 4 × 4 bits = 2 bytes/vector\nRaw float32: 8 × 4 = 32 bytes/vector\n\nReconstruction MSE: {error:.5f}\nDataset MSE: {config['mse']:.5f}\nNeighbor Recall@5: {config['recall']:.3f}\n\nCodebooks add {config['book_bytes']} bytes.\nPayload compression is not total RAM.", va="top", fontsize=10, linespacing=1.5)
        fig.suptitle("Educational PQ · real codebook assignment and reconstruction; stages replayed")
    gif(folder, "06_product_quantization.gif", draw, range(21), fps, width=15, panels=3)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    names = [f"m={r['m']}\nK={r['codewords']}" for r in data["configs"]]
    axes[0].bar(names, [r["mse"] for r in data["configs"]], color=C["structure"])
    axes[0].set(ylabel="Mean squared reconstruction error", title="Observed reconstruction error")
    axes[1].bar(names, [r["recall"] for r in data["configs"]], color=C["result"])
    axes[1].set(ylabel="Neighbor Recall@5", ylim=(0, 1), title="Independent synthetic queries")
    png(folder, "06_compression_error_tradeoff.png", fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    original_distances = np.linalg.norm(data["vectors"]-data["queries"][0], axis=1)
    reconstructed_distances = np.linalg.norm(config["reconstructed"]-data["queries"][0], axis=1)
    ax.hist(original_distances, bins=20, alpha=.6, label="Original distances")
    ax.hist(reconstructed_distances, bins=20, alpha=.6, label="PQ reconstructed distances")
    ax.set(xlabel="Euclidean distance to fixed query (8D)", ylabel="Vector count", title="Quantization changes query distances and can change rankings")
    ax.legend()
    png(folder, "06_distance_distributions.png", fig)


def comparison(folder, seed, n, fps, quick):
    data = graph_data(seed)
    x, q = data["vectors"], data["query"]
    exact = core.exact_trace(x, q, 3)
    graph = data["runs"]["3"]
    model = core.lloyd_trace(x, 4, seed)
    query_model = core.ivf_probe(model, q, 3, 1)
    candidates = query_model["candidates"]
    count = 24

    def draw(fig, axes, frame):
        e = exact[round(frame*(len(exact)-1)/(count-1))]
        g = graph["frames"][round(frame*(len(graph["frames"])-1)/(count-1))]
        stop = round(frame * len(candidates)/(count-1))
        current = candidates[:stop]
        _, ids = core.ranked_candidates(np.array([q]), x, current, 3)
        states = [(e["ids"], e["evaluated"], e["calculations"], "Exact"),
                  (g["ids"], g["evaluated"], g["calculations"], "Graph-inspired, ef=3"),
                  (ids[0][ids[0]>=0], current, len(current)+4, "IVF, one list + 4 centroids")]
        for ax, (ids, evaluated, work, name) in zip(axes, states):
            recall = len(set(ids) & set(data["truth"])) / 3
            points(ax, x, q, ids, evaluated,
                   f"{name}\nEvaluated={len(evaluated)}; distances={work}\nRecall={recall:.2f}; IDs={[int(i) for i in ids]}")
            missed = [i for i in data["truth"] if i not in ids]
            ax.scatter(x[missed, 0], x[missed, 1], facecolors="none", edgecolors=C["rejected"], s=120, label="Missed exact neighbors")
            ax.legend(fontsize=7)
        fig.suptitle("Same vectors, query, k=3 and squared L2 · logical progress, not wall-clock time")
    gif(folder, "07_exact_vs_hnsw_vs_ivf.gif", draw, range(count), fps, width=14, panels=3)


def benchmark_plots(folder, rows, metadata):
    page(folder / "08_faiss_recall_latency.html", "benchmark", "08 · Measured FAISS search trade-offs",
         "Actual CPU FAISS measurements; choose a matched distribution, corpus size and dimension before comparing configurations. Six warm-up queries and repeated serial queries; serialized bytes are not runtime memory.",
         {"rows": rows, "sizes": metadata["sizes"], "dimensions": metadata["dimensions"]})
    largest, dimension = max(metadata["sizes"]), max(metadata["dimensions"])
    matched = [r for r in rows if r["n"] == largest and r["dimension"] == dimension and r["distribution"] == "gaussian"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for family, color in (("Flat", C["evaluated"]), ("HNSW", C["structure"]), ("IVF", C["result"])):
        selected = [r for r in matched if r["family"] == family]
        axes[0, 0].scatter([r["p95_ms"] for r in selected], [r["recall"] for r in selected], label=family, color=color)
    axes[0, 0].set(xlabel="p95 query latency (ms)", ylabel="Neighbor Recall@5", title="Matched Gaussian slice")
    axes[0, 0].legend(fontsize=8)
    for row in matched:
        if row["family"] == "HNSW":
            axes[0, 1].scatter(row["efSearch"], row["recall"], label=f"M={row['M']}", color=C["structure"])
        if row["family"] == "IVF":
            axes[0, 2].scatter(row["nprobe"], row["recall"], color=C["result"])
    axes[0, 1].set(xlabel="efSearch", ylabel="Recall@5", title="HNSW · both M values")
    axes[0, 2].set(xlabel="nprobe", ylabel="Recall@5", title="IVF · both nlist values")
    for distribution, linestyle in (("gaussian", "-"), ("clustered", "--")):
        for family in ("Flat", "HNSW", "IVF"):
            selected = [r for r in rows if r["distribution"] == distribution and r["family"] == family
                        and r["dimension"] == dimension and (r["M"] in (0, 8)) and (r["efSearch"] in (0, 32))
                        and (r["nlist"] in (0, 16)) and (r["nprobe"] in (0, 4))]
            selected.sort(key=lambda r:r["n"])
            axes[0, 3].plot([r["n"] for r in selected], [r["p95_ms"] for r in selected], linestyle, marker="o", label=family+" "+distribution)
    axes[0, 3].set(xlabel="Database vectors", ylabel="p95 latency (ms)", title="Fixed d, selected parameters")
    axes[0, 3].legend(fontsize=6)
    for family in ("Flat", "HNSW", "IVF"):
        selected = [r for r in rows if r["distribution"] == "gaussian" and r["n"] == largest and r["family"] == family
                    and r["M"] in (0, 8) and r["efSearch"] in (0, 32) and r["nlist"] in (0, 16) and r["nprobe"] in (0, 4)]
        selected.sort(key=lambda r:r["dimension"])
        axes[1, 0].plot([r["dimension"] for r in selected], [r["p95_ms"] for r in selected], "o-", label=family)
    axes[1, 0].set(xlabel="Dimensions", ylabel="p95 latency (ms)", title="Fixed n, Gaussian geometry")
    axes[1, 0].legend(fontsize=8)
    labels = [f"{r['family']}\nM{r['M']}/L{r['nlist']}" for r in matched]
    axes[1, 1].bar(range(len(matched)), [r["serialized_bytes"]/1024 for r in matched], color=C["structure"])
    axes[1, 1].set(xticks=range(len(labels)), xticklabels=labels, ylabel="Serialized KiB (not RAM)", title="All matched configurations")
    axes[1, 1].tick_params(axis="x", labelsize=6)
    axes[1, 2].bar(range(len(matched)), [r["construction_s"] for r in matched], color=C["evaluated"])
    axes[1, 2].set(xlabel="Matched configuration row", ylabel="Train + add seconds", title="Build times shared by query sweeps")
    frontier = sorted([r for r in matched if r["pareto"]], key=lambda r:r["p95_ms"])
    axes[1, 3].scatter([r["p95_ms"] for r in matched], [r["recall"] for r in matched], color=C["unvisited"])
    axes[1, 3].plot([r["p95_ms"] for r in frontier], [r["recall"] for r in frontier], "o-", color=C["result"])
    axes[1, 3].set(xlabel="p95 latency (ms)", ylabel="Recall@5", title="Observed Pareto frontier")
    fig.suptitle(f"Real FAISS CPU measurements · seed {metadata['seed']} · no semantic relevance or production inference")
    fig.tight_layout(rect=(0, 0, 1, .95))
    png(folder, "08_faiss_parameter_sweeps.png", fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for distribution, marker in (("gaussian", "o"), ("clustered", "s")):
        selected = [r for r in rows if r["n"] == largest and r["dimension"] == dimension and r["distribution"] == distribution]
        ax.scatter([r["p95_ms"] for r in selected], [r["recall"] for r in selected], marker=marker, label=distribution)
        frontier = sorted([r for r in selected if r["pareto"]], key=lambda r:r["p95_ms"])
        ax.plot([r["p95_ms"] for r in frontier], [r["recall"] for r in frontier], "--", alpha=.6)
    ax.set(xlabel="Measured warm p95 query latency (ms)", ylabel="Neighbor Recall@5", title=f"Observed Pareto frontiers · n={largest}, d={dimension}\nSeparate geometry slices; timing noise can change membership")
    ax.legend()
    png(folder, "08_faiss_pareto_frontier.png", fig)


def dimension(folder, seed, n, fps, quick):
    rows = core.dimensional_samples(seed)
    page(folder / "09_high_dimensional_geometry.html", "dimension", "09 · Random high-dimensional geometry",
         "Independent Gaussian samples; distances and cosine are evaluated in the original dimension. Concentration is distribution-specific and does not establish semantic embedding quality.", {"rows": rows})
    csv_file(folder / "09_dimension_results.csv", [{k:v for k,v in row.items() if k not in ("distances", "cosine")} for row in rows])

    def draw(fig, axes, frame):
        row = rows[frame % len(rows)]
        axes[0].hist(row["distances"]/row["distances"].mean(), bins=25, range=(0, 2), color=C["evaluated"])
        axes[0].set(xlabel="Euclidean distance / sample mean", ylabel="Sampled pair count", xlim=(0, 2), title=f"d={row['dimension']} · CV={row['distance_cv']:.3f}")
        axes[1].hist(row["cosine"], bins=25, range=(-1, 1), color=C["structure"])
        axes[1].set(xlabel="Cosine similarity", ylabel="Sampled pair count", xlim=(-1, 1), title="256 independent pairs; not all pairwise distances")
        fig.suptitle("Distance concentration depends on distribution · independent Gaussian control")
    gif(folder, "09_distance_concentration.gif", draw, list(range(7))*2, max(1, fps//2), panels=2)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    ds = [r["dimension"] for r in rows]
    axes[0].plot(ds, [r["distance_cv"] for r in rows], "o-")
    axes[0].set(xlabel="Dimensions", ylabel="Distance std / mean", title="Relative concentration", xscale="log")
    axes[1].plot(ds, [r["nearest"] for r in rows], "o-", label="Nearest")
    axes[1].plot(ds, [r["farthest"] for r in rows], "o-", label="Farthest")
    axes[1].set(xlabel="Dimensions", ylabel="L2 to fixed query / 128 vectors", xscale="log")
    axes[1].legend()
    axes[2].plot(ds, [r["raw_bytes"]/1024 for r in rows], "o-")
    axes[2].set(xlabel="Dimensions", ylabel="Raw float32 KiB / 128 vectors", title="Arithmetic storage only", xscale="log")
    fig.tight_layout()
    png(folder, "09_dimension_analysis.png", fig)
    rng = np.random.default_rng(seed)
    x, q = rng.normal(size=(120, 128)), rng.normal(size=(1, 128))
    projection = PCA(n_components=3, svd_solver="full").fit(x)
    coordinates, query = projection.transform(x), projection.transform(q)[0]
    _, original = exact_l2(x, q, 5)
    projected, _ = core.metric_ranking(coordinates, query, 5)
    page(folder / "09_high_dimensional_projection.html", "space", "09 · PCA can distort neighbor relationships",
         f"Rankings here use projected 3D coordinates only for comparison. Original 128D exact top-5={original[0].tolist()}; projected top-5={projected.tolist()}. PCA fits documents only. Projection overlap is not a quality score for the original encoder.",
         {"vectors": coordinates, "labels": np.zeros(len(x), dtype=int), "centers": [query.tolist()], "domains": ["Projected Gaussian vectors"]})
    (folder / "09_projection_record.json").write_text(json.dumps({"original_ids":original[0].tolist(), "projected_ids":projected.tolist(), "explained_variance_ratio":projection.explained_variance_ratio_.tolist()}), encoding="utf-8")


def filter_data(seed=79):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(200, 2))
    q = np.array([0., 0.])
    # Eligible IDs are deliberately far from the query to expose the budget trap.
    order = np.argsort(np.linalg.norm(x-q, axis=1), kind="stable")
    eligibility, metadata = {}, {}
    for fraction in (1., .1, .01):
        selected = set(order[-max(1, int(len(x)*fraction)):].tolist())
        records = [{"tenant":"A" if i in selected else "B", "category":"legal" if i%2 else "finance",
                    "version":2, "access":1} for i in range(len(x))]
        result = core.filtered_search(x, q, records, budget=10)
        eligibility[str(fraction).rstrip('0').rstrip('.') if fraction==1 else str(fraction)] = result["eligible"].tolist()
        metadata[str(fraction)] = records
    return {"vectors":x, "query":q, "eligibility":eligibility, "metadata":metadata}


def filtering(folder, seed, n, fps, quick):
    data = filter_data(seed)
    page(folder / "10_filter_selectivity.html", "filter", "10 · Eligibility changes the candidate universe",
         "Constructed budget trap: tenant A occupies the farthest vectors. Records also carry category, version and access metadata. The exact baseline restricts eligibility first; global search may underfill after filtering. This does not implement real access control.", data)
    results = []
    for fraction, records in data["metadata"].items():
        for budget in (5, 10, 50, 100, 200):
            result = core.filtered_search(data["vectors"], data["query"], records, budget=budget)
            results.append({"eligible_fraction":float(fraction), "budget":budget, "eligible_count":int(result["eligible"].sum()),
                            "returned_count":int(np.sum(result["post"]>=0)), "eligible_neighbor_recall":result["recall"]})
    csv_file(folder / "10_filter_results.csv", results)
    budgets = [5, 10, 25, 50, 100, 150, 190, 200]

    def draw(fig, axes, frame):
        budget = budgets[frame%len(budgets)]
        result = core.filtered_search(data["vectors"], data["query"], data["metadata"]["0.1"], budget=budget)
        x = data["vectors"]
        _, unfiltered = exact_l2(x, [data["query"]], 5)
        colors = np.where(result["eligible"], C["structure"], C["unvisited"])
        points(axes[0], x, data["query"], unfiltered[0],
               title="Unfiltered exact top-5\nNo eligibility constraint applied", colors=colors)
        unauthorized = [i for i in unfiltered[0] if i >= 0 and not result["eligible"][i]]
        axes[0].scatter(x[unauthorized,0],x[unauthorized,1],marker="x",color=C["rejected"],s=100,label="Ineligible result")
        points(axes[1], x, data["query"], result["post"], result["global"],
               f"Global search → filter · budget={budget}\nReturned={np.sum(result['post']>=0)} / 5; recall={result['recall']:.2f}", colors=colors)
        rejected = result["global"][~result["eligible"][result["global"]]]
        axes[1].scatter(x[rejected,0],x[rejected,1],marker="x",color=C["rejected"],s=25,alpha=.5,label="Rejected candidates")
        points(axes[2], x, data["query"], result["truth"],
               title="Exact restricted to eligible records\nOnly eligible IDs reach the final result", colors=colors)
        for ax in axes:
            ax.scatter([],[],color=C["structure"],label="Eligible records")
            ax.set_xlim(x[:,0].min()-.25,x[:,0].max()+.25)
            ax.set_ylim(x[:,1].min()-.25,x[:,1].max()+.25)
            ax.set_aspect("equal",adjustable="box")
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles,["Global candidates" if label=="Evaluated" else label for label in labels],fontsize=7)
        fig.suptitle("Metadata control · 10% eligible, deliberately far away; global budget can waste candidates")
    gif(folder, "10_metadata_filtering.gif", draw, list(range(8))*2, max(1, fps//2), width=15, panels=3)


def hybrid(folder, seed, n, fps, quick):
    data = core.hybrid_fixture()
    page(folder / "11_rank_fusion_interactive.html", "hybrid", "11 · Combine complementary retrieval lists",
         "Document-fitted TF-IDF versus handcrafted dense vectors, fused by RRF. Query meanings and relevance labels are authored for this tiny corpus, not a validated retrieval benchmark. Exact identifiers and paraphrases ask different questions.", data)
    query = data["queries"][1]
    fused, contributions = core.rrf([query["lexical"], query["dense"]], 60)
    ids = sorted(set(query["lexical"]) | set(query["dense"]))

    def draw(fig, axes, frame):
        progress = frame/15
        ax = axes[0]
        positions=core.rank_positions(query["lexical"],query["dense"],fused,progress)
        for item in ids:
            position=positions[item]
            ax.scatter(progress, position, s=150, c=C["result"] if item in query["relevant"] else C["unvisited"])
            ax.annotate(f"D{item}", (progress,position), xytext=(8,0), textcoords="offset points")
        ax.set(xlim=(-.1,1.2), ylim=(8,0), xlabel="Ranking transition (illustrative interpolation)", ylabel="Rank (1 is best)", title="Lists → fused ranking; interpolation is not a search trace")
        scores = np.array([contributions[item] for item in fused])
        axes[1].barh([f"D{i}" for i in fused], scores[:,0], label="TF-IDF rank", color=C["evaluated"])
        axes[1].barh([f"D{i}" for i in fused], scores[:,1], left=scores[:,0], label="Authored dense rank", color=C["structure"])
        axes[1].invert_yaxis()
        axes[1].set(xlabel="RRF contribution: 1/(60 + one-based rank)", title="Absent from a list → zero contribution")
        axes[1].legend(fontsize=8)
        fig.suptitle("Hybrid retrieval · authored semantic geometry, real TF-IDF and actual RRF arithmetic")
    gif(folder, "11_hybrid_retrieval.gif", draw, range(16), fps, panels=2)
    fig, ax = plt.subplots(figsize=(10,5))
    scores = np.array([contributions[item] for item in fused])
    ax.bar([f"D{i}" for i in fused], scores[:,0], label="TF-IDF rank", color=C["evaluated"])
    ax.bar([f"D{i}" for i in fused], scores[:,1], bottom=scores[:,0], label="Authored dense rank", color=C["structure"])
    ax.set(xlabel="Document ID in fused order", ylabel="RRF score (not probability)", title="Synthetic paraphrase query · green relevance labels are authored judgments")
    ax.legend()
    png(folder, "11_retrieval_rankings.png", fig)


def architecture(folder, seed, n, fps, quick):
    pipeline = core.context_pipeline(90)
    trace = core.retrieval_states(90)
    query_stages = [state["stage"] for state in trace]
    ingest_stages = ["Documents", "OCR / parsing", "Chunk + source IDs", "Embeddings", "Vector index", "Metadata store"]
    frames = [(flow, segment, float(progress)) for flow, stages in
              (("ingestion",ingest_stages),("query",query_stages))
              for segment in range(len(stages)-1) for progress in np.linspace(0,1,3 if quick else 5)]

    def draw(fig, axes, frame):
        ax = axes[0]
        ax.axis("off")
        ax.set(xlim=(0,1),ylim=(0,1))
        flow, segment, progress = frames[frame]
        for label, y, names in (("ingestion",.86,ingest_stages),("query",.53,query_stages)):
            positions = np.linspace(.04,.96,len(names))
            for i,(position,name) in enumerate(zip(positions,names)):
                active = label == flow and i == segment + int(progress >= .5)
                ax.text(position,y,name.replace(' ','\n'),ha='center',va='center',fontsize=9,
                        bbox={"boxstyle":"round,pad=.5","fc":"#ffdf8c" if active else "#e5eef9","ec":C["evaluated"]})
                if i:
                    ax.annotate('',xy=(position-.035,y),xytext=(positions[i-1]+.035,y),arrowprops={"arrowstyle":"->","color":C["structure"]})
        names = ingest_stages if flow == "ingestion" else query_stages
        positions = np.linspace(.04,.96,len(names))
        moving_x = (1-progress)*positions[segment] + progress*positions[segment+1]
        if flow == "ingestion":
            labels = sorted({r["source"] for r in pipeline["retrieved"]}) if segment < 2 else [r["id"]+"["+r["source"]+"]" for r in pipeline["retrieved"]]
            for row,label in enumerate(labels):
                y = .79 - row*.025
                ax.scatter(moving_x,y,s=65,color=C["evaluated"])
                ax.annotate(label,(moving_x,y),xytext=(7,0),textcoords="offset points",fontsize=8,va="center")
            details = f"Ingestion: {names[segment]} → {names[segment+1]}; four source documents become eight source-tagged chunks."
        else:
            source,destination = trace[segment],trace[segment+1]
            destination_ids = [r["id"] for r in destination["records"]]
            if segment < 4:
                ax.scatter(moving_x,.43,marker="*",s=150,color=C["query"])
                ax.annotate("Q",(moving_x,.43),xytext=(7,0),textcoords="offset points",fontsize=10)
            for row,record in enumerate(source["records"]):
                retained = record["id"] in destination_ids
                destination_row = destination_ids.index(record["id"]) if retained else row
                y = .43 - ((1-progress)*row+progress*destination_row)*.03
                token_x = moving_x
                rejected = not retained and progress >= .5
                ax.scatter(token_x,y,s=70,color=C["rejected"] if rejected else C["result"],marker="x" if rejected else "o")
                ax.annotate(record["id"]+"["+record["source"]+"]",(token_x,y),xytext=(7,0),textcoords="offset points",fontsize=8,va="center")
            token_text = f"; context={destination['token_units']}/{destination['budget']} synthetic token units" if destination["token_units"] is not None else ""
            details = f"Handoff to {destination['stage']}: {[r['id'] for r in destination['records']]}\nRemoved at this handoff: {destination['removed']}{token_text}"
        ax.text(.02,.105,details,fontsize=10,va="center")
        ax.text(.02,.01,"Conceptual motion; scores and token counts are authored. No OCR, LLM, database or model reranker is called.",fontsize=9)
        fig.suptitle("Retrieval architecture · moving source-tagged chunks; rejected records stop at their gate")
    gif(folder, "12_rag_retrieval_architecture.gif", draw, range(len(frames)), fps, width=16, height=7)
    fig, ax = plt.subplots(figsize=(12,5))
    ax.axis("off")
    rows = [["FAISS", "Similarity-search library", "You supply metadata, policy, serving"],
            ["pgvector", "PostgreSQL extension", "SQL, relational records, vector indexes"],
            ["Pinecone", "Managed retrieval", "Record/metadata and managed operations"],
            ["Weaviate", "Vector database", "Vector + BM25 hybrid search"],
            ["Vertex AI Vector Search", "Managed Google Cloud retrieval", "Index/endpoint serving model"]]
    table = ax.table(cellText=rows, colLabels=["Technology", "Responsibility", "Architecture discussion"], cellLoc="left", loc="center",colWidths=[.23,.30,.47])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1,2.6)
    ax.set_title("Conceptual technology comparison · no service performance measurements",pad=24)
    png(folder, "12_vector_database_architectures.png", fig)
    (folder / "12_pipeline_record.json").write_text(json.dumps({**pipeline,"animation_trace":trace},indent=2),encoding="utf-8")


def storage(folder, seed, n, fps, quick):
    page(folder / "13_vector_storage_calculator.html", "storage", "13 · Calculate vector representation storage",
         "Theoretical byte accounting, not measured runtime RAM. Control corpus size, dimensions, representation, replicas and explicit graph/metadata assumptions. GB and GiB are distinct units; PQ includes packed codes and float32 codebooks.", {})


GENERATORS = {"space":space,"metrics":metrics,"exact":exact,"hnsw":hnsw,"ivf":ivf,"pq":pq,
              "comparison":comparison,"dimension":dimension,"filter":filtering,"hybrid":hybrid,
              "architecture":architecture,"storage":storage}
