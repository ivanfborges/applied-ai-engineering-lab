# MLOps interview questions

1. **What does MLOps add to software delivery?**
   Data and learned parameters change behavior without a code change. Track
   lineage and evaluate statistical quality alongside functional behavior,
   controlled delivery and operational health.

2. **How do tracking and a registry differ?**
   A run records how an artifact was produced. A registry names and versions
   artifacts and their lifecycle metadata. In this example, rejected models
   remain tracked while no registered version is created.

3. **Why not choose the highest test score?**
   That uses the test set for selection and makes its reported quality
   optimistic. Select using validation; reserve the test protocol for a frozen
   candidate. Repeated release gating can also exhaust test independence.

4. **What does a `challenger` alias guarantee?**
   It points to one version in a registry at lookup time. It does not enforce
   human approval or update a model already loaded into a service. Resolve and
   record the version actually used for inference.

5. **What would you need to reproduce a run?**
   Data snapshot and ordering, split identity, code, preprocessing, parameters,
   random state and environment. Hashes identify content but cannot recreate
   missing data; a dependency range is not an exact environment lock.

6. **Does drift justify immediate retraining?**
   Investigate schema failures, collection changes, seasonality and labeled
   quality first. A mean shift can be harmless; concept drift can occur with
   stable feature means. Retraining on corrupted data can worsen the system.

7. **How do you monitor with delayed labels?**
   Log stable prediction IDs and model versions, join mature outcomes and
   report label coverage/delay. Compare equally mature cohorts and relevant
   subgroups; use unlabeled diagnostics as provisional investigation signals.

8. **How would a production promotion gate differ from this one?**
   It would compare with an incumbent under a predeclared protocol, quantify
   uncertainty, check calibration/subgroup/business outcomes, enforce measured
   serving constraints and bind authorization to the exact release artifact.

9. **When do you choose batch, canary or shadow?**
   Batch describes serving cadence; canary and shadow describe release
   strategies. Batch suits noninteractive scoring. A canary limits exposure;
   shadow validates behavior on mirrored inputs without acting on its outputs.
   Shadow cannot directly measure the business effect of candidate decisions.

10. **What must rollback restore?**
    A compatible model, application, environment, feature contract and serving
    configuration, followed by verification of the version actually serving.
    Registry metadata alone neither releases code nor reverses past actions.

11. **Does continuous training require continuous deployment?**
    No. Training can automatically propose candidates while evaluation and
    human or policy approval remain release gates. Automation level should
    follow retraining frequency, risk and operational ownership.

12. **What changes for an LLM application?**
    Track the whole application: model/provider configuration, prompts, corpus,
    retrieval/index versions, tools and policies. Add semantic, grounding,
    safety and cost/latency evaluation. This Day 101 code does not run an LLM.
