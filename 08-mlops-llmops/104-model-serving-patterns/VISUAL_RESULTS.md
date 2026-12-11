# Day 104 visual experiment record

[Visual lab and reproduction commands](VISUAL_LAB.md) · [Original queue study](notes.md#executed-on-2026-12-10)

## Synthetic laboratory run · 2026-12-10

Recorded from the full seed-42 gallery in Python 3.11.14, NumPy 2.4.6,
Matplotlib 3.11.2, Pillow 12.3.0 and Plotly 6.9.0. The quick gallery executed
the eight core experiments. Separate quick invocations also executed latency
decomposition, async jobs, container serving and cost. The full mode executed
all twelve and saved each effective configuration and its metrics. These
observations are distinct from the earlier single-seed queue example in the
technical notes.

All interpretation candidates below require author review. Values use model
time or pure analytical arithmetic. Cost values use synthetic units.

| Experiment and question | Configuration and observed result | Interpretation candidate and limit |
|---|---|---|
| Serving patterns · can first output move while completion stays fixed? | Six synthetic requests, the same fixed classifier, one worker, offline cutoff 3.4 s. Mean first output was 473.8 ms for streaming and 925.0 ms for synchronous online, with the same 925.0 ms mean completion. The offline snapshot completed at a mean delay of 3,170 ms from arrival. | Transport buffering and usable output could change the gain. Offline uses a separate illustrative batch cost and an explicit snapshot cutoff. |
| Saturation · what does bounding a buffer expose? | A 12 s Poisson episode at nominal 15.51 req/s and service rate 10 req/s submitted 193 requests. Unbounded: 132 completed, 61 unfinished, peak queue 61. Queue limit 6: 130 completed, 59 rejected, 4 unfinished. A single 550 ms deferral: 118 completed, 65 rejected, 10 unfinished. | Admission changes which jobs appear in the latency sample. A one-pass external deferral can increase rejections under sustained overload. |
| M/M/1 · does replicated p95 approach the stationary value? | Six seeds, 55,000 arrivals each, 5,000 discarded, service 10 req/s. At 80% utilization, mean replicate p95 was 1,521 ms, analytical 1,498 ms, between-replicate SD 55 ms. At 98%, the corresponding values were 12,209 ms, 14,979 ms and 1,893 ms. | More near-saturation warm-up and independent replications may be required. The SD describes replicate spread. |
| Surfaces · where do stationary values exist? | A 32 × 32 rate grid masks $\lambda \ge \mu$. At the default point 8 and 12 req/s, analytical mean response is 250 ms and mean waiting population is 1.33. | The operating margin shrinks toward the diagonal. These are model expectations from a grid of analytical values. |
| Batching · does the timer improve this workload's p95? | Shared bursty input at nominal 12 req/s for 9 s, max 4 items, 45 ms overhead plus 55 ms per item. Static and dynamic (250 ms timeout) each completed 104, with p95 of 2,196 ms and 2,211 ms respectively. | The timeout trades off smaller batches and collection delay. This one seeded experiment suggests no benefit for this particular p95 comparison. |
| Latency decomposition · how much does a 2× faster model save? | Serial arithmetic. Inference-heavy preset changes 322 ms to 202 ms. Queue-heavy preset changes 426 ms to 392.5 ms. | The speedup depends on the fraction of the serial path spent in inference. Parallel work needs a critical-path model. |
| Token streaming · which delivery metric changes? | 12 synthetic tokens, prompt processing 850 ms, first decode 180 ms, and seeded inter-token intervals. First output was 1,030 ms streaming and 2,334 ms buffered. Both completed at 2,334 ms. Generation TPOT was 118.55 ms. | Early delivery changes responsiveness. Computation is a shared synthetic schedule without a tokenizer or transport. |
| Async jobs · what follows an acceptance receipt? | Simulated 40 ms receipt, up to two retries and exponential backoff with jitter. 54 logical jobs produced 33 completions, 11 permanent failures, 6 dead-lettered and 4 unfinished. The fixture suppressed 13 duplicate deliveries and recorded 36 retry attempts. | A receipt covers acceptance, while terminal state accounts for the outcome. Queue durability and external effects are conceptual. |
| Scaling · what does keeping a replica warm trade off? | Four policies shared one 30 s time-varying trace. Scale-to-zero completed 197 jobs with 11 rejections and p95 457 ms. A warm floor completed 206 with 2 rejections and p95 410 ms. Modeled idle slot time rose from 45.05 s to 52.47 s. | A warm floor can cover idle-to-busy transitions at an idle-capacity cost. This is a periodic toy policy and one trace. |
| Container rollout · can readiness precede traffic? | Scripted replica reaches ready at 5.6 s. A 25% canary policy starts at 6 s, sends one of four arrivals to v2 in this window and restores the v1 route at 8 s. | Readiness, health, traffic rules and request evidence answer separate rollout questions. This replay has fixed event times. |
| Cost · how does coverage change the comparison? | At nominal 10 req/s with shared bursty traffic, a fixed three-instance candidate completed 88.7%, with p95 726 ms and cost/success 0.01855. The lowest unit-cost point in the unconstrained frontier was a scale-to-zero policy with limit 1, cost/success 0.01656, completion 49.3% and p95 2,013 ms. | Budget and completion coverage can exclude a candidate with a lower unit cost. Prices, retries and workload are hypothetical. |
| Enterprise paths · can rebuilds coexist with interactive reads? | The scripted fixture tracks three documents, four questions and one rebuild. v2 becomes active at 9 s, and each question pins the active index when submitted. | Version activation defines a consistent read boundary. The diagram represents responsibilities and fixed durations. |

## Preview candidates

The full gallery contains 13 GIFs, 7 PNGs, 14 interactive HTML pages, two CSVs,
13 JSON records and the index. Relative paths are listed in the visual lab
guide. Review these three for a small public preview set:

- `animations/serving_patterns_comparison.gif` shows the delivery contracts on
  the same clock.
- `figures/utilization_vs_latency.png` shows both the analytical shape and
  replicate variation.
- `animations/hybrid_enterprise_ai_architecture.gif` shows how the contracts
  coexist inside a document application.

The generated run, including these candidates, is stored under ignored
`outputs/` for author review. The README links to the generator and guide.

## Presentation rerun · 2026-12-11

The full seed-42 gallery was regenerated after separating the replay titles
from the counters and aligning the enterprise route colors with the stages.
All 14 per-experiment JSON and CSV records matched the previous gallery
byte for byte. Both full runs, the quick gallery and the four separate runs
have distinct output directories. The numerical observations above retain
the date of the original full run.
