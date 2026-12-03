"""Validated mathematical models for the offline visual laboratory."""

from math import sqrt

import networkx as nx
import numpy as np

from from_scratch import majority_probability, probability


def positive_int(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def pipeline_probability(reliability: float, stages: int, attempts: int = 1) -> float:
    p = probability(reliability, "reliability")
    positive_int(stages, "stages")
    positive_int(attempts, "attempts")
    return (1 - (1 - p)**attempts)**stages


def critic_probabilities(q: float, alpha: float, beta: float) -> dict:
    q = probability(q, "q")
    alpha = probability(alpha, "alpha")
    beta = probability(beta, "beta")
    cells = np.array([[q * (1 - beta), q * beta],
                      [(1 - q) * alpha, (1 - q) * (1 - alpha)]])
    coverage = float(cells[:, 0].sum())
    return {"cells": cells, "coverage": coverage,
            "accepted_accuracy": float(cells[0, 0] / coverage) if coverage else None}


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    positive_int(trials, "trials")
    if type(successes) is not int or not 0 <= successes <= trials:
        raise ValueError("successes must be an integer in [0, trials]")
    if not np.isfinite(z) or z <= 0:
        raise ValueError("z must be positive and finite")
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / denominator
    return (0.0 if successes == 0 else max(0.0, center - half),
            1.0 if successes == trials else min(1.0, center + half))


def topology(kind: str, n: int) -> nx.Graph:
    positive_int(n, "n")
    if n < 3:
        raise ValueError("topology demonstrations require at least three nodes")
    if kind == "star":
        return nx.star_graph(n - 1)
    if kind == "tree":
        return nx.Graph((i, (i - 1) // 2) for i in range(1, n))
    if kind == "ring":
        return nx.cycle_graph(n)
    if kind == "mesh":
        return nx.complete_graph(n)
    raise ValueError("kind must be star, tree, ring or mesh")


def topology_metrics(kind: str, n: int) -> dict:
    graph = topology(kind, n)
    edges = graph.number_of_edges()
    return {"topology": kind, "nodes": n, "edges": edges,
            "mean_degree": 2 * edges / n, "density": nx.density(graph),
            "diameter": nx.diameter(graph),
            "mean_path": nx.average_shortest_path_length(graph),
            "max_degree": max(dict(graph.degree()).values())}


def routing_matrix(error: float) -> np.ndarray:
    error = probability(error, "error")
    matrix = np.full((3, 3), error / 2)
    np.fill_diagonal(matrix, 1 - error)
    return matrix


TASK_WEIGHTS = np.array([0.4, 0.35, 0.25])
WORKER_SUCCESS = np.array([[0.94, 0.15, 0.25],
                           [0.10, 0.99, 0.15],
                           [0.20, 0.10, 0.90]])
TASK_NAMES = ("Research", "Calculation", "Data analysis")


def routing_success(error: float, reroute: bool = False, detection: float = 0.8) -> float:
    detection = probability(detection, "detection")
    if type(reroute) is not bool:
        raise ValueError("reroute must be bool")
    conditional = WORKER_SUCCESS.copy()
    if reroute:
        for truth in range(3):
            for selected in range(3):
                if selected != truth:
                    conditional[truth, selected] = (
                        detection * WORKER_SUCCESS[truth, truth]
                        + (1 - detection) * WORKER_SUCCESS[truth, selected])
    return float((TASK_WEIGHTS[:, None] * routing_matrix(error) * conditional).sum())


def pareto_mask(cost: np.ndarray, latency: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """Minimize cost/latency and maximize quality; equal points remain efficient."""
    values = np.column_stack((cost, latency, -np.asarray(quality)))
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Pareto inputs must be finite one-dimensional arrays of equal length")
    if any(np.asarray(x).ndim != 1 for x in (cost, latency, quality)):
        raise ValueError("Pareto inputs must be one dimensional")
    if np.any(values[:, :2] < 0) or np.any((np.asarray(quality) < 0) | (np.asarray(quality) > 1)):
        raise ValueError("cost and latency must be nonnegative; quality must lie in [0, 1]")
    return np.array([not np.any(np.all(values <= point, axis=1)
                               & np.any(values < point, axis=1)) for point in values])
