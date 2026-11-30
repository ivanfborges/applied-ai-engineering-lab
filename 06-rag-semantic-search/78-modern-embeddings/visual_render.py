"""Scientific raster exports; every frame is derived from calculated state."""

from __future__ import annotations

import io
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from from_scratch import normalize_rows, pairwise_scores, rank_scores
from visual_core import geometry, radial_interpolation
from visual_data import CATEGORY_COLORS, CORPUS, JUDGED_QUERIES, PROBES

BLUE, ORANGE, GREEN, RED = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.titleweight": "bold", "savefig.facecolor": "white"})


def save_png(path, figure, dpi):
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def save_gif(path, frames, draw, fps, dpi, size=(10, 6)):
    images = []
    for state in frames:
        figure = plt.figure(figsize=size)
        draw(figure, state)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=dpi)
        plt.close(figure)
        buffer.seek(0)
        with Image.open(buffer) as image:
            images.append(image.convert("RGB").quantize(colors=192))
    durations = [round(1000 / fps)] * len(images)
    durations[0] = durations[-1] = 900
    images[0].save(path, save_all=True, append_images=images[1:], loop=0, duration=durations, optimize=False)
    for image in images:
        image.close()


def sphere_wire(axis):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 18), np.linspace(0, np.pi, 12))
    axis.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#8fa5b8", alpha=0.18, linewidth=0.5)


def axes3d(axis, limit=None, labels=("x", "y", "z")):
    axis.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2])
    if limit:
        axis.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
    axis.set_box_aspect((1, 1, 1))


def geometry_gif(folder, cfg):
    n = max(4, cfg.frames // 3)
    states = [("Angle changes; |B|=1.4", float(a), 1.4) for a in np.linspace(0, 180, n)]
    states += [("Positive magnitude changes; angle=40°", 40, float(r)) for r in np.linspace(0.2, 2.5, n)]
    states += [("Radial normalization; angle=40°", 40, float(r)) for r in np.linspace(2.5, 1, n)]
    def draw(fig, state):
        stage, angle, magnitude = state
        data = geometry(angle, magnitude)
        ax = fig.add_axes((0.1, 0.16, 0.55, 0.7))
        circle = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(circle), np.sin(circle), ":", color="#99aabb", label="Unit circle")
        b = data["b"]
        ax.quiver([0, 0], [0, 0], [1, b[0]], [0, b[1]], angles="xy", scale_units="xy", scale=1, color=[BLUE, ORANGE])
        ax.plot([0, b[0], b[0]], [0, 0, b[1]], "--", color=GREEN, label="Projection onto A")
        arc = np.linspace(0, np.deg2rad(angle), 50)
        ax.plot(0.3*np.cos(arc), 0.3*np.sin(arc), color=RED)
        ax.axhline(0, color="#aabbcc", lw=0.7); ax.axvline(0, color="#aabbcc", lw=0.7)
        ax.set(xlim=(-2.8, 2.8), ylim=(-0.5, 2.8), xlabel="x", ylabel="y", aspect="equal")
        ax.legend(loc="upper left", fontsize=9)
        fig.suptitle("Cosine similarity: direction versus magnitude", y=0.96)
        fig.text(0.67, 0.76, f"{textwrap.fill(stage,28)}\n\nA=(1,0), |A|=1 (blue)\nB=({b[0]:.3f}, {b[1]:.3f}) (orange)\nangle={angle:.1f}°; |B|={magnitude:.3f}\n\ncosine={data['cosine']:.4f}\ndot={data['dot']:.4f}\ncosine distance={data['cosine_distance']:.4f}\nEuclidean={data['euclidean']:.4f}", va="top", fontsize=10)
        fig.text(0.1, 0.04, "Analytical geometry | cosine=cos(θ); dot=r cos(θ); Euclidean=√(1+r²−2r cos(θ))", fontsize=10)
    save_gif(folder / "01_cosine_similarity_geometry.gif", states, draw, cfg.fps, cfg.dpi)


def surface_gif(folder, cfg):
    angle, radius = np.meshgrid(np.linspace(0, 180, 23), np.linspace(0.1, 3, 14))
    cosine = np.cos(np.deg2rad(angle))
    def draw(fig, alpha):
        r = (1-alpha) * radius + alpha
        values = [cosine, r*cosine, np.sqrt(1+r*r-2*r*cosine), 1-cosine]
        for i, (name, z, limits) in enumerate(zip(["Cosine", "Dot", "Euclidean", "Cosine distance"], values, [(-1, 1), (-3, 3), (0, 4), (0, 2)])):
            ax = fig.add_subplot(2, 2, i+1, projection="3d")
            ax.plot_surface(angle, radius, z, cmap="viridis", linewidth=0)
            ax.set(xlabel="Angle °", ylabel="Original |B|", zlabel=name, zlim=limits, title=name)
            ax.tick_params(labelsize=8)
        fig.suptitle(f"Analytical metric surfaces | radial normalization α={alpha:.2f}")
        fig.subplots_adjust(top=0.9, bottom=0.07, hspace=0.3, wspace=0.15)
        fig.text(0.1, 0.01, "Effective radius=(1−α)r+α. At α=1 all directions are unit vectors; no measured latency or quality.", fontsize=10)
    save_gif(folder / "03_metric_surfaces_comparison.gif", np.linspace(0, 1, cfg.frames), draw, cfg.fps, cfg.dpi, (12, 8))


def normalization(folder, vectors, cfg):
    def draw(fig, alpha):
        ax = fig.add_axes((.04,.18,.62,.70), projection="3d")
        sphere_wire(ax)
        current = radial_interpolation(vectors, alpha)
        for i, (original, vector) in enumerate(zip(vectors, current)):
            ax.plot([original[0], vector[0]], [original[1], vector[1]], [original[2], vector[2]], ":", color="#8899aa")
            ax.quiver(0, 0, 0, *vector, color=list(CATEGORY_COLORS.values())[i % 8], arrow_length_ratio=0.08)
            ax.text(*vector, f"V{i+1}", fontsize=9)
        axes3d(ax, 2.8)
        fig.suptitle(f"Synthetic vectors: radial L2 normalization α={alpha:.2f}")
        norms="Vector   original → current\n\n"+'\n'.join(f"V{i+1}        {np.linalg.norm(original):.2f} → {np.linalg.norm(vector):.2f}" for i,(original,vector) in enumerate(zip(vectors,current)))
        fig.text(.69,.75,norms,va="top",fontsize=10)
        fig.text(0.08, 0.04, "v(α)=(1−α)v+α v/||v|| | final norms=1; direction and cosine preserved | zero/nonfinite rejected", fontsize=10)
    save_gif(folder / "04_l2_normalization.gif", np.linspace(0, 1, cfg.frames), draw, cfg.fps, cfg.dpi)
    x, y = np.meshgrid(np.linspace(-2, 2, 13), np.linspace(-2, 2, 13))
    norm = np.hypot(x, y)
    safe = np.where(norm == 0, 1, norm)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.quiver(x, y, x/safe-x, y/safe-y, color=BLUE)
    t = np.linspace(0, 2*np.pi, 100)
    ax.plot(np.cos(t), np.sin(t), color=ORANGE, label="Unit circle")
    ax.scatter([0], [0], marker="x", color=RED, label="Zero excluded")
    ax.set(title="Analytical normalization displacement field: v/||v|| − v", xlabel="x", ylabel="y", aspect="equal")
    ax.legend(); save_png(folder / "04_normalization_vector_field.png", fig, cfg.dpi)


def ranking(folder, cfg):
    query = np.array([[1., 0.]])
    documents = np.array([[2., .2], [.9, .4], [-1., 0.], [1., 1.]])
    def draw(fig, alpha):
        vectors = radial_interpolation(documents, alpha)
        for col, metric in enumerate(("cosine", "dot", "euclidean"), 1):
            ax = fig.add_subplot(1, 3, col)
            scores = pairwise_scores(query, vectors, metric)
            order = rank_scores(scores, 4, largest=metric != "euclidean")[0]
            ax.barh(np.arange(4), scores[0, order], color=[list(CATEGORY_COLORS.values())[i] for i in order])
            ax.set_yticks(range(4), [f"{rank+1}: {'ABCD'[i]}" for rank, i in enumerate(order)])
            ax.invert_yaxis()
            ax.set(xlim=(-1.1, 2.2), xlabel="Actual score", title=metric)
        fig.suptitle(f"Synthetic exact rankings during radial normalization | α={alpha:.2f}")
        fig.subplots_adjust(wspace=0.6, left=0.08, bottom=0.2, top=0.83)
        fig.text(0.08, 0.06, "Cosine/dot: maximize. Euclidean: minimize. Ranking changes use calculated scores, not invented positions.", fontsize=10)
    save_gif(folder / "05_ranking_equivalence.gif", np.linspace(0, 1, cfg.frames), draw, cfg.fps, cfg.dpi)
    cosine = np.linspace(-1, 1, 200)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(cosine, 1-cosine, label="Cosine distance = 1−cosine", color=BLUE)
    ax.plot(cosine, 2*(1-cosine), label="Unit squared Euclidean = 2(1−cosine)", color=ORANGE)
    ax.plot(cosine, np.sqrt(2*(1-cosine)), label="Unit Euclidean = √(2(1−cosine))", color=GREEN)
    ax.set(title="Analytical identities on the unit sphere", xlabel="Cosine similarity", ylabel="Distance or squared distance")
    ax.legend(); ax.grid(alpha=.2); save_png(folder / "05_metric_relationships.png", fig, cfg.dpi)


def semantic_space(folder, semantic, cfg):
    xyz = semantic["coordinates"]
    ratio = semantic["explained_variance_ratio"]
    fig, ax = plt.subplots(figsize=(11, 7))
    for category, color in CATEGORY_COLORS.items():
        indices = [i for i, row in enumerate(CORPUS) if row["category"] == category]
        ax.scatter(xyz[indices, 0], xyz[indices, 1], color=color, label=category, s=30)
        for i in indices:
            ax.annotate(CORPUS[i]["id"], xyz[i, :2], xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.set(title=f"Real pretrained embeddings, lossy PCA | PC1+2={ratio[:2].sum():.1%} variance", xlabel=f"PC1 ({ratio[0]:.1%})", ylabel=f"PC2 ({ratio[1]:.1%})")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=4, fontsize=9)
    fig.subplots_adjust(bottom=.24)
    fig.text(.1, .01, "48 synthetic texts; colors are manual categories. Projected distances are not retrieval scores.", fontsize=10)
    save_png(folder / "06_semantic_embedding_space_2d.png", fig, cfg.dpi)
    def draw(fig, angle):
        ax = fig.add_subplot(111, projection="3d")
        for category, color in CATEGORY_COLORS.items():
            indices = [i for i, row in enumerate(CORPUS) if row["category"] == category]
            ax.scatter(*xyz[indices].T, color=color, label=category, s=25)
        axes3d(ax, labels=("PC1", "PC2", "PC3"))
        ax.view_init(elev=23, azim=angle)
        ax.set_title(f"Real sentence embeddings | 3D PCA retains {ratio.sum():.1%} variance")
        ax.legend(loc="upper left", bbox_to_anchor=(1.03, .95), fontsize=8)
        fig.subplots_adjust(left=.02, right=.75, bottom=.14, top=.9)
        fig.text(.07, .03, "Camera rotation only; PCA coordinates do not change. Full 384D cosine remains the search metric.", fontsize=10)
    save_gif(folder / "06_semantic_embedding_rotation.gif", np.linspace(0, 360, cfg.frames, endpoint=False), draw, cfg.fps, cfg.dpi)


def semantic_heatmap(folder, semantic, cfg):
    scores = semantic["probe_scores"]
    labels = [f"P{i+1:02}" for i in range(len(PROBES))]
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(scores, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(12), labels, rotation=45); ax.set_yticks(range(12), labels)
    for i in range(12):
        for j in range(12):
            ax.text(j, i, f"{scores[i,j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(scores[i,j]) > .6 else "#202b37")
    fig.colorbar(image, ax=ax, label="Measured cosine in original 384D space", shrink=.75)
    ax.set(title="Real sentence probes: measured pair similarities", xlabel="Sentence ID", ylabel="Sentence ID")
    fig.text(.12, .02, "P01–03 paraphrases | P04–06 deadline/negation | P07–08 bank senses\nP09–10 article identifiers | P11 health | P12 recipe. Full texts in HTML hover and visual_data.py.", fontsize=10)
    fig.subplots_adjust(bottom=.15); save_png(folder / "07_semantic_similarity_heatmap.png", fig, cfg.dpi)


def pooling(folder, data, cfg):
    tokens = data["tokens"][0]
    labels = [f"{token} [{int(token_id)}; m={int(mask)}]" for token, token_id, mask in zip(tokens, data["ids"][0], data["mask"][0])]
    fig, ax = plt.subplots(figsize=(11, 7))
    image = ax.imshow(data["hidden"][0, :, :24], cmap="RdBu_r", aspect="auto")
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set(title="Actual contextual Transformer states; selected hidden dimensions", xlabel="Hidden dimension (0–23 of 384)", ylabel="Token [ID; inclusion mask]")
    fig.colorbar(image, ax=ax, label="Contextual activation")
    fig.subplots_adjust(left=.28, bottom=.12)
    fig.text(.1, .02, "These are final contextual hidden states, not the original embedding lookup vectors.", fontsize=10)
    save_png(folder / "08_contextual_token_embeddings.png", fig, cfg.dpi)
    masked = data["pooled"][0]
    unmasked = data["unmasked"][0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    axes[0].plot(masked[:32], label="Masked mean", color=BLUE)
    axes[0].plot(unmasked[:32], label="Unmasked mean with padding", color=ORANGE)
    axes[0].set(xlabel="Hidden dimension (0–31)", ylabel="Pooled activation", title="Padding changes the pooled vector")
    axes[0].legend(fontsize=9)
    axes[1].bar(["Manual vs ST\nmax abs error", "Masked/unmasked\nL2 difference"], [data["max_absolute_error"], np.linalg.norm(masked-unmasked)], color=[GREEN, ORANGE])
    axes[1].set(ylabel="Observed magnitude", title="Pinned chain: Transformer → mean → Normalize")
    fig.suptitle("Real pretrained model pooling, including its additional Normalize module")
    fig.tight_layout(); save_png(folder / "08_pooling_comparison.png", fig, cfg.dpi)
    included = np.flatnonzero(data["mask"][0])
    states = list(range(1, len(included)+1))
    def draw(fig, count):
        ax = fig.add_subplot(111)
        partial = data["hidden"][0, included[:count]].mean(axis=0)
        ax.plot(partial[:24], color=BLUE, label=f"Mean of first {count} included tokens")
        ax.plot(masked[:24], "--", color=GREEN, label="Final masked mean")
        ax.set(xlim=(0, 23), ylim=(-3, 3), xlabel="Hidden dimension (0–23)", ylabel="Activation", title="Real token contributions to masked mean pooling")
        ax.legend()
        fig.text(.1, .02, "Included: " + ", ".join(tokens[i] for i in included[:count]) + "\nPadding is excluded; final vector is then L2-normalized.", fontsize=10)
        fig.subplots_adjust(bottom=.22)
    save_gif(folder / "08_pooling_process.gif", states, draw, cfg.fps, cfg.dpi)


def contrastive(folder, data, cfg):
    selected = data["runs"][1]
    steps = np.unique(np.linspace(0, data["steps"], cfg.frames).astype(int))
    def draw(fig, step):
        ax = fig.add_subplot(121, projection="3d")
        points = selected["states"][step]
        ax.scatter(*points[:3].T, color=BLUE, s=55, label="Anchors")
        ax.scatter(*points[3:].T, color=ORANGE, s=55, label="Positive candidates")
        for i in range(3):
            ax.plot(*points[[i, i+3]].T, color=GREEN, lw=2)
            ax.text(*points[i], f"A{i+1}", fontsize=9)
            ax.text(*points[i+3], f"P{i+1}", fontsize=9)
        ax.plot(*points[[0, 4]].T, "--", color=RED, label="Hard negative A1/P2")
        ax.plot(*points[[0, 5]].T, ":", color="#777", label="Other negative A1/P3")
        axes3d(ax, 1.1)
        ax.set_title(f"Actual SGD step {step}; τ={selected['temperature']}")
        ax.legend(fontsize=8, loc="upper left")
        curve = fig.add_subplot(122)
        for run in data["runs"]:
            curve.plot(range(step+1), run["loss"][:step+1], label=f"τ={run['temperature']}")
        curve.set(xlim=(0, data["steps"]), ylim=(0, max(max(run["loss"]) for run in data["runs"])*1.05), xlabel="Actual optimization step", ylabel="InfoNCE loss", title="Matched initialization; different temperatures")
        curve.legend(fontsize=9)
        fig.text(.06, .03, "Synthetic learnable vectors, not Transformer training. Green=positive pair; dashed=hard negative.\nCurrent mean positive cosine=" + f"{selected['positive'][step]:.3f}; hard negative={selected['hard_negative'][step]:.3f}", fontsize=10)
        fig.subplots_adjust(bottom=.2, wspace=.3, top=.88)
    save_gif(folder / "09_contrastive_learning.gif", steps, draw, cfg.fps, cfg.dpi, (12, 6.5))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for run in data["runs"]:
        axes[0].plot(run["loss"], label=f"τ={run['temperature']}")
        axes[1].plot(run["positive"], label=f"τ={run['temperature']}")
    for ax in axes:
        ax.set_xlabel("SGD step"); ax.legend()
    axes[0].set(title="Actual contrastive loss", ylabel="InfoNCE")
    axes[1].set(title="Mean positive-pair cosine", ylabel="Cosine", ylim=(-1, 1))
    fig.tight_layout(); save_png(folder / "09_contrastive_loss.png", fig, cfg.dpi)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for run in data["runs"]:
        axes[0].plot(run["negative"], label=f"τ={run['temperature']}")
        axes[1].plot(run["hard_negative"], label=f"τ={run['temperature']}")
    for ax in axes:
        ax.set(xlabel="SGD step", ylabel="Cosine", ylim=(-1, 1)); ax.legend()
    axes[0].set_title("Other-anchor positive candidates act as negatives")
    axes[1].set_title("Actual hard-negative pair A1/P2")
    fig.tight_layout(); save_png(folder / "09_temperature_comparison.png", fig, cfg.dpi)


def concentration(folder, data, cfg):
    centers = (data["bins"][:-1] + data["bins"][1:]) / 2
    fig, ax = plt.subplots(figsize=(10, 6))
    for row in data["rows"]:
        ax.step(centers, row["density"], where="mid", label=f"{row['dimension']}D", alpha=.8)
    ax.set(title=f"Synthetic random directions | {data['samples']} independent pairs per dimension", xlabel="Cosine", ylabel="Density, common bins", xlim=(-1, 1))
    ax.legend(ncol=3); save_png(folder / "10_similarity_distributions.png", fig, cfg.dpi)
    dims = [row["dimension"] for row in data["rows"]]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.loglog(dims, [row["std"] for row in data["rows"]], "o-", color=BLUE, label="Empirical SD")
    ax.loglog(dims, [row["theoretical_std"] for row in data["rows"]], "--", color=ORANGE, label="Theory 1/√d")
    ax.set(title="Concentration: empirical SD versus isotropic theory", xlabel="Dimensions (log)", ylabel="Standard deviation (log)")
    ax.legend(); ax.grid(alpha=.2); save_png(folder / "10_dimension_vs_variance.png", fig, cfg.dpi)
    ymax = max(max(row["density"]) for row in data["rows"]) * 1.05
    def draw(fig, row):
        ax = fig.add_subplot(111)
        ax.bar(centers, row["density"], width=np.diff(data["bins"]), color=BLUE, alpha=.8, label="Empirical density")
        ax.set(xlim=(-1, 1), ylim=(0, ymax), xlabel="Original cosine", ylabel="Density", title=f"Independent random unit directions | d={row['dimension']}")
        ax.legend()
        fig.text(.1, .03, f"n={data['samples']} pairs; mean={row['mean']:.4f}; SD={row['std']:.4f}; theoretical SD={row['theoretical_std']:.4f}\nSame bins and axis limits in every frame. Trained neural embeddings need not be isotropic.", fontsize=10)
        fig.subplots_adjust(bottom=.2)
    save_gif(folder / "10_similarity_concentration.gif", data["rows"], draw, max(1, cfg.fps//3), cfg.dpi)


def anisotropy(folder, data, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    bins = np.linspace(-1, 1, 61)
    for name, color in [("isotropic", BLUE), ("shared_direction", ORANGE)]:
        row = data[name]
        axes[0].hist(row["pairwise"], bins=bins, density=True, alpha=.55, label=name, color=color)
        axes[1].plot(range(1, 4), row["pca_explained_variance_ratio"], "o-", label=name, color=color)
    axes[0].set(title="Normalized vectors, off-diagonal pairs", xlabel="Cosine", ylabel="Density")
    axes[1].set(title="Centered PCA variance (first 3 PCs)", xlabel="PC number", ylabel="Explained variance ratio")
    for ax in axes: ax.legend(fontsize=9)
    fig.tight_layout(); save_png(folder / "11_similarity_distributions.png", fig, cfg.dpi)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    max_count = max(data[name]["max_occurrences"] for name in ("isotropic", "shared_direction"))
    bins = np.arange(max_count+2)-.5
    for ax, name, color in zip(axes, ("isotropic", "shared_direction"), (BLUE, ORANGE)):
        row = data[name]
        ax.hist(row["counts"], bins=bins, color=color)
        ax.set(title=f"{name}\noccurrence skew={row['hub_skewness']:.3f}", xlabel=f"Top-{data['k']} neighbor occurrences per document", ylabel="Number of documents", xlim=(-.5, max_count+.5))
    fig.suptitle("Synthetic hubness: exclude self, matched n/d/k, both conditions normalized")
    fig.tight_layout(); save_png(folder / "11_hubness_distribution.png", fig, cfg.dpi)


def search_animation(folder, semantic, cfg):
    xyz = semantic["coordinates"]
    # Pauses repeat actual query states; connecting lines are never interpolation of embeddings.
    states = np.repeat(np.arange(4), max(2, cfg.frames//4))
    limit = max(np.max(np.abs(xyz)), np.max(np.abs(semantic["query_coordinates"]))) * 1.1
    def draw(fig, index):
        ax = fig.add_subplot(111, projection="3d")
        q = semantic["query_coordinates"][index]
        selected = rank_scores(semantic["dense_scores"][index:index+1], cfg.top_k)[0]
        ax.scatter(*xyz.T, color="#b8c6d1", s=18, label="All documents")
        ax.scatter(*xyz[selected].T, color=ORANGE, s=40, label="Retrieved in original dimensions")
        ax.scatter(*q, color=BLUE, marker="D", s=65, label="Query transformed by document PCA")
        for i in selected:
            ax.plot(*np.vstack([q, xyz[i]]).T, color=ORANGE, alpha=.6)
            ax.text(*xyz[i], CORPUS[i]["id"], fontsize=8)
        axes3d(ax, limit, labels=("PC1", "PC2", "PC3"))
        ax.set_title(f"Query {index+1}: {JUDGED_QUERIES[index]['text']}", fontsize=11)
        ax.legend(loc="upper left", fontsize=8)
        fig.text(.07, .04, "Original-space top K: " + ", ".join(f"{CORPUS[i]['id']}={semantic['dense_scores'][index,i]:.3f}" for i in selected) + "\nLossy projected proximity may disagree; search never uses PCA distances.", fontsize=10)
        fig.subplots_adjust(bottom=.2)
    save_gif(folder / "12_semantic_search.gif", states, draw, cfg.fps, cfg.dpi)


def sparse_dense(folder, semantic, cfg):
    sparse = semantic["sparse"]
    dense = semantic["vectors"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    lexical = sparse[0].toarray()[0]
    indices = np.flatnonzero(lexical)
    axes[0,0].bar(range(len(indices)), lexical[indices], color=BLUE)
    axes[0,0].set_xticks(range(len(indices)), semantic["vocabulary"][indices], rotation=40, ha="right", fontsize=8)
    axes[0,0].set(title="D01 nonzero lexical components", ylabel="TF-IDF weight")
    axes[0,1].bar(range(dense.shape[1]), dense[0], color=ORANGE, width=1)
    axes[0,1].set(title="D01 dense components (actual model)", xlabel="Embedding dimension", ylabel="Activation")
    axes[1,0].hist(sparse.data, bins=25, alpha=.7, label="TF-IDF nonzeros", color=BLUE)
    axes[1,0].hist(dense[dense != 0], bins=40, alpha=.7, label="Dense nonzeros", color=ORANGE)
    axes[1,0].set(title="Nonzero values, all documents", xlabel="Component value", ylabel="Count"); axes[1,0].legend()
    axes[1,1].axis("off")
    axes[1,1].text(.05, .9, f"Same {len(CORPUS)} synthetic documents\n\nTF-IDF: {sparse.shape[1]} dimensions\nZeros: {1-sparse.nnz/(sparse.shape[0]*sparse.shape[1]):.2%}\nD01 norm: {np.linalg.norm(lexical):.6f}\n\nDense: {dense.shape[1]} dimensions\nZeros: {np.mean(dense==0):.2%}\nD01 norm: {np.linalg.norm(dense[0]):.6f}", va="top")
    fig.suptitle("Real dense output versus document-fitted sparse representation")
    fig.tight_layout(); save_png(folder / "13_sparse_vs_dense_vectors.png", fig, cfg.dpi)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    labels = [f"Q{i+1}: {row['query']['kind']}" for i,row in enumerate(semantic["retrieval"])]
    positions = np.arange(len(labels))
    for offset, (method, color) in enumerate([("dense", BLUE), ("sparse", ORANGE), ("RRF", GREEN)]):
        axes[0].barh(positions+(offset-1)*.22, [row["metrics"][method]["precision"] for row in semantic["retrieval"]], height=.22, color=color, label=method)
        axes[1].barh(positions+(offset-1)*.22, [row["metrics"][method]["recall"] for row in semantic["retrieval"]], height=.22, color=color, label=method)
    for ax in axes:
        ax.set_yticks(positions, labels, fontsize=9); ax.set_xlim(0,1); ax.legend()
    axes[0].set(title=f"Precision@{cfg.top_k}", xlabel=f"Fraction of top {cfg.top_k} judged relevant")
    axes[1].set(title=f"Recall@{cfg.top_k}", xlabel="Fraction of declared relevant set retrieved")
    fig.suptitle("Synthetic provisional judgments — author review required; not a held-out benchmark")
    fig.tight_layout(); save_png(folder / "13_hybrid_retrieval_comparison.png", fig, cfg.dpi)


def architecture(folder, reranking, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    sequences = [("Bi-encoder: independent vectors", ["OFFLINE: documents → encoder → index", "ONLINE: query → encoder", "cosine(query, indexed documents)", "retrieve K candidates"]),
                 ("Cross-encoder: joint pair scoring", ["Only the retrieved K candidates", "[query, document] → joint Transformer", "one relevance logit per pair", "rerank the same candidate set"])]
    for ax, (title, sequence) in zip(axes, sequences):
        ax.axis("off"); ax.set_title(title)
        for i, step in enumerate(sequence):
            ax.text(.5, .85-i*.2, step, ha="center", bbox=dict(boxstyle="round,pad=.5", fc="#e5eff7", ec=BLUE), fontsize=10)
            if i < 3: ax.annotate("", xy=(.5,.72-i*.2), xytext=(.5,.8-i*.2), arrowprops=dict(arrowstyle="->",color=ORANGE))
    fig.text(.08,.03,"Architectural illustration. Reranker cannot recover an excluded document; logits are not calibrated probabilities.",fontsize=10)
    save_png(folder / "14_biencoder_vs_crossencoder.png", fig, cfg.dpi)
    initial = reranking["candidate_indices"].tolist()
    final = reranking["reranked_indices"].tolist()
    def draw(fig, alpha):
        ax = fig.add_subplot(111)
        for rank, index in enumerate(initial):
            end = final.index(index)
            ax.plot([0, alpha], [rank+1, rank+1+alpha*(end-rank)], color=list(CATEGORY_COLORS.values())[rank % 8], lw=3)
            ax.text(alpha+.03, rank+1+alpha*(end-rank), CORPUS[index]["id"], va="center")
        ax.set(xlim=(-.05,1.25), ylim=(len(initial)+.5,.5), xticks=[0,1], xticklabels=["Dense cosine rank", "Cross-encoder logit rank"], ylabel="Rank", title="Measured endpoint rankings; interpolated transition is presentation only")
        fig.text(.1,.02,"Real pretrained pair scores on the initial candidate set. Animation interpolation is not a training trajectory.",fontsize=10)
    save_gif(folder / "14_reranking_transition.gif", np.linspace(0,1,cfg.frames), draw, cfg.fps, cfg.dpi)


def storage(folder, cfg):
    dims = np.array([384,768,1536,3072])
    fig, ax = plt.subplots(figsize=(10,6))
    positions = np.arange(4)
    for i,(name,bytes_per,color) in enumerate([("float32",4,BLUE),("float16",2,ORANGE),("int8",1,GREEN)]):
        ax.bar(positions+(i-1)*.22,1e6*dims*bytes_per/1e9,width=.22,label=name,color=color)
    ax.set_xticks(positions,[str(d) for d in dims]);ax.set(title="Analytical raw storage for one million vectors",xlabel="Dimensions",ylabel="Decimal GB (10⁹ bytes)")
    ax.legend();fig.text(.08,.02,"GiB=bytes/2³⁰. Excludes indexes, metadata, replication and quantization overhead. No memory benchmark.",fontsize=10)
    fig.subplots_adjust(bottom=.15);save_png(folder / "15_storage_comparison.png",fig,cfg.dpi)
