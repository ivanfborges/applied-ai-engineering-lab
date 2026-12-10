# Primary references

Consulted for implementation on December 10, 2026. The exact locally executed
versions are recorded with each run; these documentation URLs may evolve.

- [Google Cloud: MLOps continuous delivery and automation pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning): lifecycle, validation, automation levels and the distinction between CI/CD and continuous training.
- [MLflow experiment tracking](https://mlflow.org/docs/latest/tracking/): runs, parameters, metrics, artifacts and model URIs.
- [MLflow registry workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/): registration, database-backed registry, mutable aliases and version-specific loading.
- [MLflow backend stores](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/): relational metadata storage and the separate artifact store.
- [MLflow scikit-learn API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.sklearn.html): `log_model(name=...)`, signatures, requirements and `load_model` used here with the MLflow 3 API.
- [scikit-learn Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html): fitted preprocessing and estimator composition, distinct from workflow orchestration.
- [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html): leakage and consistent preprocessing.
- [scikit-learn make_classification](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_classification.html): synthetic generator used here. No public dataset is downloaded.

The local mean-shift statistic and policy rules are deliberately small
educational implementations. They are not MLflow replacements, calibrated
drift tests or a complete release-governance system. Thresholds are design
choices requiring author review.
