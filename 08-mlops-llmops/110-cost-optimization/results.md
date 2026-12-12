# Local experiment record

## 2026-12-12 — Paired policy comparison

**Hypothesis.** A single-policy reduction in modeled spend may preserve
outcomes when it changes only pricing. Input trimming, routing, escalation or
spend caps can change which tasks succeed. Validation should recover some
routed successes while increasing spend relative to routing alone.

**Configuration.** Codex ran `example.py --tasks 10000 --seed 42` locally on
Windows with Python 3.11.14. Each policy saw the same 10,000 code-generated
tasks, including 2,472 hard and 3,028 offline-eligible tasks. The observed
counts come from Bernoulli draws with probabilities 25% and 30%, respectively.
Each task shares its prefix, correctness and validator draws across policies.
The same correctness draw makes the small model's successes a subset of the
premium model's successes on the easy slice. There is no public dataset or
trained model.

- Full and trimmed inputs are 3,000 and 1,800 tokens, respectively. The shared prefix is 1,600 tokens. Realized outputs are 240/easy and 360/hard, with a 512-token ceiling for admission.
- Full-context correctness probabilities are 94% for small/easy, 99% for premium/easy and 92% for premium/hard. Trimming reduces these probabilities by 18 percentage points for evidence-dependent tasks, which occur with probability 30% for easy and 75% for hard tasks.
- Eligible, non-batch first calls have a 60% prefix-hit probability when caching is enabled. Fallback starts with uncached input. The validator rejects 85% of incorrect and 5% of correct small answers and costs USD 0.0002 per use. A premium answer is delivered after a completed premium call, with success determined by the synthetic label.
- Each task has a cap of USD 0.018. The tight-cap variant lowers only that cap to USD 0.004. The single-mechanism rows change one policy setting relative to premium direct. Routing plus fallback adds validation and one possible second call to routing. Combined enables all five mechanisms.

Fictional USD rates per million tokens.

| Model | Standard input | Cached input | Standard output | Batch input | Batch output |
|---|---:|---:|---:|---:|---:|
| Small | 0.50 | 0.05 | 2.00 | 0.25 | 1.00 |
| Premium | 3.00 | 0.30 | 12.00 | 1.50 | 6.00 |

**Observed results.** Spend includes all started inference calls and any
charged validation. Hard success counts use all 2,472 offered hard tasks.
Fallback counts refer to completed second calls.

| Policy | Total USD | USD/success | Successful | Hard successes | Wrong deliveries | Blocked | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Premium direct | 122.3597 | 0.012563 | 9,740 | 2,282 | 260 | 0 | 0 |
| Token budget only | 86.3597 | 0.009584 | 9,011 | 1,941 | 989 | 0 | 0 |
| Prefix cache only | 96.5390 | 0.009912 | 9,740 | 2,282 | 260 | 0 | 0 |
| Batch tariff only | 103.8240 | 0.010660 | 9,740 | 2,282 | 260 | 0 | 0 |
| Routing only | 47.8325 | 0.005111 | 9,359 | 2,282 | 641 | 0 | 0 |
| Routing + fallback | 58.4025 | 0.006026 | 9,691 | 2,282 | 309 | 0 | 763 |
| Combined | 31.4447 | 0.003509 | 8,962 | 1,941 | 1,038 | 0 | 1,069 |
| Combined, tight cap | 8.0850 | 0.001273 | 6,350 | 0 | 109 | 3,541 | 0 |

**Interpretation candidates for author review.** Prefix caching and batch
pricing preserve success because each changes only the tariff in this fixture.
Relative to routing alone, validation and fallback recover 332 successful tasks
and raise spend by USD 10.57. Combined trims cost per success while
losing 341 successful hard tasks relative to direct premium. Tightening the cap
blocks all 2,472 hard tasks, so its favorable aggregate cost is paired with zero
hard-slice success. Among these eight rows, an illustrative floor of 97% overall
success and 90% hard-slice success leaves premium direct, prefix cache only and
batch tariff only eligible. Prefix cache only has the lowest modeled spend of
those three. The example does not select or deploy any policy.

**Limitations.** The conclusions are conditional on one synthetic draw, the
shared correctness threshold, perfectly observed difficulty, the token-count
fixture and assumed tariffs. The validator's probabilities are conditioned on
hidden fixture correctness. Cache creation, eviction, batch queues, provider
failures, human review and end-to-end latency are outside this experiment.

## 2026-12-12 — Fixed-cost cascade check

**Hypothesis and configuration.** With small inference at USD 0.004, validation
at USD 0.001 and premium inference at USD 0.020, the equation predicts equal spend at
a 75% fallback rate. Codex ran `from_scratch.py` locally with Python 3.11.14.

**Result.** The computed cascade cost at fallback rates of 25%, 75% and 100%
was USD 0.010, 0.020 and 0.025, respectively. Direct premium cost was USD 0.020 in
each comparison.

**Interpretation candidate for author review.** Above the threshold, the fixed
small-model and validation costs outweigh the reduction in premium calls.
The threshold applies to fixed prices per stage and assumes that every requested
fallback runs. It gives no quality or latency threshold and does not estimate
the economics of the paired workload above.
