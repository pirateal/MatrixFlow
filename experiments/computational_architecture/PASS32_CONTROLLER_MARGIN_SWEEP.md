# Pass 32 — Cost-Controller Margin Sensitivity

## Objective

Pass31 showed that spatial source geometry changes sparse-frontier work. Pass32 holds the workload and source patterns fixed while sweeping the controller's safety margin. The purpose is to determine whether the default 5% margin is too conservative, too aggressive, or reasonably stable across clustered, evenly distributed and random changes.

## Method

Reuse the Pass31 implementation and exact same source-generation rules. Benchmark 128 and 256 changed tiles for each of the three patterns. Sweep margins 0%, 1%, 5% and 10%. Use the same 4D weighted lattice, eight recurrence iterations, fixed initial state and deterministic inputs. Each case uses five timed repeats.

GitHub Actions run [51579734233](https://github.com/actions/runs/51579734233) completed successfully: all 69 workflow steps passed, including 33 tests. All 24 margin-sweep cases returned exact_match=true.

## Results

Entries show whether the controller stayed sparse or switched to dense (iteration), followed by Pass27 sparse time divided by adaptive time. A ratio above 1 means adaptive execution was faster.

| Pattern / changes | 0% margin | 1% margin | 5% margin | 10% margin |
|---|---|---|---|---|
| Clustered / 128 | Sparse, 0.997× | Sparse, 0.998× | Sparse, 0.997× | Sparse, 1.000× |
| Clustered / 256 | Sparse, 0.998× | Sparse, 0.997× | Sparse, 0.996× | Sparse, 0.998× |
| Even / 128 | Dense @4, 1.139× | Dense @4, 1.138× | Dense @5, 1.118× | Dense @5, 1.118× |
| Even / 256 | Dense @3, 1.190× | Dense @3, 1.184× | Dense @3, 1.189× | Dense @4, 1.161× |
| Random / 128 | Dense @5, 1.093× | Dense @5, 1.088× | Dense @6, 1.067× | Dense @6, 1.071× |
| Random / 256 | Dense @4, 1.142× | Dense @4, 1.148× | Dense @4, 1.143× | Dense @5, 1.137× |

All 24 outputs matched the full reference. Clustered changes remained sparse at all margins. Even and random distributions switched at high densities. The 0–1% settings generally switched earlier and achieved similar or slightly better timings than 5%; 10% delayed some switches and reduced the gain. Differences between 0%, 1% and 5% are small and should not be overinterpreted.

## Interpretation

- A lower margin is not indiscriminately aggressive: clustered workloads still remain sparse because their predicted sparse future cost is far below dense cost.
- A 1% margin is a candidate for a follow-up default, because it tends to switch one iteration earlier than 5% for dispersed workloads without forcing dense execution for clustered inputs.
- Do not change the production/default margin yet. The controller's measured decisions vary across CI runs as dense-step calibration changes with runtime conditions. Repeat on multiple runner instances and validate against real CPU hardware before selecting a default.
- The best next improvement is to stabilize cost estimation (e.g. use multiple samples/robust medians and account for materialization size) rather than tuning a percentage to a single benchmark.

## Accounting

Common background trajectory generation and dense-step calibration remain outside the timed sparse/adaptive comparison. These are perturbation-update policy timings, not cold-start end-to-end speedups. The controller is still a synchronous software model, not asynchronous hardware.
