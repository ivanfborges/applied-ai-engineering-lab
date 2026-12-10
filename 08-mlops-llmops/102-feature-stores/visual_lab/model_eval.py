"""Chronological evaluation of a synthetic next-day transaction failure target."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .simulation import FEATURES, HOUR, Dataset, FeatureHistory


@dataclass(frozen=True)
class EvaluationData:
    requests: pd.DataFrame
    correct: pd.DataFrame
    leaky: pd.DataFrame
    skewed: pd.DataFrame
    train: np.ndarray
    test: np.ndarray


def prepare_evaluation(data: Dataset, history: FeatureHistory, ttl_hours: int) -> EvaluationData:
    requests = data.requests.sort_values(["prediction_time", "entity_id"], ignore_index=True)
    times = requests["prediction_time"].drop_duplicates().tolist()
    if len(times) < 5:
        raise ValueError("Model evaluation needs at least five prediction dates")
    test_start = times[int(len(times) * .72)]
    # The training label window must end before the first held-out prediction.
    train = (requests["label_end"] < test_start).to_numpy()
    test = (requests["prediction_time"] >= test_start).to_numpy()
    correct = history.batch(requests, ttl_hours * HOUR)
    # This deliberately queries the future latest record at the label horizon.
    invalid = requests.assign(future_cutoff=requests["label_end"] + 2 * HOUR)
    leaky = history.batch(invalid, ttl_hours * HOUR, query_time="future_cutoff")
    skewed = history.batch(requests, ttl_hours * HOUR, version="v2")
    skewed["count_24h"] = skewed["failed_24h"]
    skewed["mean_amount_30d"] = skewed["mean_amount_30d"].fillna(0)
    return EvaluationData(requests, correct, leaky, skewed, train, test)


def evaluate(data: EvaluationData) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    labels = data.requests["target"]
    train_y, test_y = labels[data.train], labels[data.test]
    if train_y.nunique() != 2 or test_y.nunique() != 2:
        raise ValueError("Both the chronological train and held-out periods need positive and negative labels")
    features = list(FEATURES)
    fitted = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                           StandardScaler(), LogisticRegression(max_iter=1000))
    leaked_fit = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               StandardScaler(), LogisticRegression(max_iter=1000))
    fitted.fit(data.correct.loc[data.train, features], train_y)
    leaked_fit.fit(data.leaky.loc[data.train, features], train_y)
    scenarios = {
        "A · Correct": (fitted, data.correct),
        "B · Future offline": (leaked_fit, data.leaky),
        "B · Valid replay": (leaked_fit, data.correct),
        "C · Skewed serving": (fitted, data.skewed),
    }
    scores = data.requests.loc[data.test, ["entity_id", "prediction_time", "target"]].reset_index(drop=True)
    summary = []
    for name, (model, inputs) in scenarios.items():
        probability = model.predict_proba(inputs.loc[data.test, features])[:, 1]
        prediction = probability >= .5
        tn, fp, fn, tp = confusion_matrix(test_y, prediction, labels=[0, 1]).ravel()
        scores[name] = probability
        summary.append({"scenario": name, "roc_auc": roc_auc_score(test_y, probability),
                        "average_precision": average_precision_score(test_y, probability),
                        "precision": precision_score(test_y, prediction, zero_division=0),
                        "recall": recall_score(test_y, prediction, zero_division=0),
                        "f1": f1_score(test_y, prediction, zero_division=0), "brier": brier_score_loss(test_y, probability),
                        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    context = {"train_rows": len(train_y), "test_rows": len(test_y), "train_prevalence": train_y.mean(),
               "test_prevalence": test_y.mean(), "train_start": data.requests.loc[data.train, "prediction_time"].min(),
               "train_end": data.requests.loc[data.train, "prediction_time"].max(),
               "train_label_end": data.requests.loc[data.train, "label_end"].max(),
               "test_start": scores["prediction_time"].min(), "test_end": scores["prediction_time"].max(),
               "future_test_rows": int((data.leaky.loc[data.test, "event_time"] > scores["prediction_time"].array).sum()),
               "decision_threshold": .5}
    return pd.DataFrame(summary), scores, context
