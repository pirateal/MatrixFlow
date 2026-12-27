# MatrixFlow Cache Hunter — Pilot Results

**Branch:** `matrixflow-cache-hunter-v1`  
**Latest Cache Hunter implementation:** `0c9ea817b25f4a3745c8f535209ddcae4e02addc`  
**20-runner acquisition evidence:** [XEON_6975PC_20_RUNNER_ACQUISITION.md](XEON_6975PC_20_RUNNER_ACQUISITION.md)  
**Date:** 2026-12-27  
**Status:** Successful 2-, 12-, and 21-candidate experiments, followed by a verified acquisition of **20 simultaneously active Intel Xeon 6975P-C runners**, each exposing exactly 480 MiB L3, across three cooperating workflow runs.

## Executive result

MatrixFlow Cache Hunter successfully discovered and qualified high-L3 GitHub-hosted runner VMs.

- A 12-candidate cohort ran all 12 candidates simultaneously for 49 seconds and reported **1,768 MiB of VM-visible L3**, including **1,480 MiB on four candidates** meeting the 256 MiB threshold.
- A 21-candidate cohort recovered all 21 reports. Its peak was **16 Cache Hunter candidates simultaneously**. The other five candidates were allocated in a later wave, not at the same time.
- During the first 16-candidate wave, four existing MatrixFlow llama.cpp RPC runner jobs were also active. That is **20 concurrent GitHub Actions jobs across the two workflows** during the same interval. The remaining Cache Hunter candidates queued and ran after earlier candidates released slots.
- The 21-candidate inventory across both waves contained **3,156 MiB visible L3**, including **2,740 MiB on eight qualified candidates**. These are historical batch totals and must not be represented as one simultaneous pool.

The strongest supported operational conclusion is that the current account/workload combination demonstrated an effective concurrency boundary of **20 total GitHub-hosted jobs**. This is consistent with GitHub's documented 20-job standard-runner limit for Free accounts, but the repository connection does not expose the account's billing plan. It is not proof of the user's plan tier or an absolute ceiling under every account configuration.

## Verified runs

| Experiment | GitHub Actions run | Result |
|---|---|---|
| Initial two-candidate implementation | [52108711980](https://github.com/pirateal/MatrixFlow/actions/runs/52108711980) | Candidate jobs succeeded and uploaded reports; coordinator failed because of a malformed API URL. |
| Corrected two-candidate pilot | [52108969945](https://github.com/pirateal/MatrixFlow/actions/runs/52108969945) | Passed. Two candidates overlapped for 49 seconds; Intel Xeon Platinum 8573C exposed 260 MiB L3 and qualified. AMD EPYC 7763 exposed 32 MiB. |
| Twelve-candidate cohort | [52109199368](https://github.com/pirateal/MatrixFlow/actions/runs/52109199368) | Passed. 12/12 reports; 49 seconds common overlap; coordinator confirmed peak 12. |
| Twenty-one-candidate boundary test | [52109535302](https://github.com/pirateal/MatrixFlow/actions/runs/52109535302) | Passed. 21/21 reports; peak 16 Cache Hunter candidates; 21 candidates were allocated in two waves. |

## Twelve-candidate simultaneous cohort

Coordinator output:

- `candidate_reports=12/12`
- `all_candidate_common_overlap_seconds=49.000`
- `peak_simultaneous_workers=12`
- `reported_vm_visible_l3_mib=1768.00`
- `qualified_workers=4 qualified_vm_visible_l3_mib=1480.00`
- `ALL_TWELVE_SIMULTANEOUS=PASS`

| CPU family | Count | Visible L3 each | Cohort total |
|---|---:|---:|---:|
| Intel Xeon 6975P-C / 6973P-C | 2 | 480 MiB | 960 MiB |
| Intel Xeon Platinum 8573C | 2 | 260 MiB | 520 MiB |
| Intel Xeon Platinum 8370C | 2 | 48 MiB | 96 MiB |
| AMD EPYC variants | 6 | 32 MiB | 192 MiB |
| **Total** | **12** | | **1,768 MiB** |

Four candidates qualified at the 256 MiB threshold. Their combined VM-visible L3 was 1,480 MiB (about 1.45 GiB). All 12 candidates ran at the same time, but only those four candidates met the high-cache qualification threshold.

## Twenty-one-candidate boundary test

The workflow requested 21 candidates with `max-parallel: 21`. At the same time, four existing MatrixFlow llama.cpp RPC worker jobs were already using GitHub-hosted runners:

- [MatrixFlow llama.cpp RPC run 52109137305](https://github.com/pirateal/MatrixFlow/actions/runs/52109137305)
- Its four jobs were `CPU RPC runner 0` through `CPU RPC runner 3`.
- They started at approximately 12:33:22 UTC and remained active while the Cache Hunter first wave was running.

The Cache Hunter run's GitHub job records show:

- First wave: 16 candidate jobs started between 12:36:45 and 12:36:53 UTC.
- Those 16 candidate jobs remained active until approximately 12:37:40–12:37:52 UTC.
- Second wave: five candidates began between 12:37:42 and 12:37:47 UTC, after the first wave released capacity.
- The coordinator recovered all 21 artifacts and calculated a peak of 16 Cache Hunter candidate jobs.
- All 21 candidates did not overlap: `all_candidate_common_overlap_seconds=-7.000`.

During the first wave, 16 Cache Hunter jobs plus the four already-running RPC jobs gives 20 simultaneous GitHub Actions jobs in the account's observed workload. The 21st Cache Hunter candidate did not add a 21st concurrent job; the queued candidates were allocated as slots became free.

### Cache inventory by wave

**First wave — 16 simultaneous Cache Hunter candidates**

- 12 AMD EPYC VMs × 32 MiB = 384 MiB.
- 2 Intel Xeon Platinum 8573C VMs × 260 MiB = 520 MiB.
- 2 Intel Xeon 6973P-C / 6975P-C VMs × 480 MiB = 960 MiB.
- **Total: 1,864 MiB VM-visible L3 simultaneously active.**
- **Qualified subset: 1,480 MiB across four candidates.**

The first-wave candidate IDs were 00, 01, 02, 03, 05, 06, 07, 09, 10, 11, 13, 14, 16, 17, 18, and 20.

**Second wave — five later candidates**

- Three Intel Xeon Platinum 8573C VMs × 260 MiB = 780 MiB.
- One Intel Xeon 6975P-C VM × 480 MiB = 480 MiB.
- One AMD EPYC VM × 32 MiB = 32 MiB.
- **Total: 1,292 MiB**, including 1,260 MiB qualified.

These five machines were not simultaneous with the first wave and must not be added to the 1,864 MiB simultaneous first-wave total.

**All 21 candidates, across both waves**

- 21/21 reports recovered.
- 3,156 MiB total visible L3 in the historical batch inventory.
- Eight candidates passed the 256 MiB threshold.
- 2,740 MiB qualified visible L3 in the historical batch inventory.
- Peak simultaneous Cache Hunter candidates: 16.

The 3,156 MiB and 2,740 MiB figures are useful acquisition-distribution measurements, not simultaneously acquired cache totals.

## Exact 20 × Xeon 6975P-C acquisition

<badge>Verified 2026-12-27 12:51:43.771 UTC</badge>

The exact target was subsequently achieved by combining three active candidate runs:

| Workflow batch | Run | Exact 6975P-C / 480 MiB workers active |
|---|---|---:|
| A | [52110738702](https://github.com/pirateal/MatrixFlow/actions/runs/52110738702) | 7 |
| B | [52110738581](https://github.com/pirateal/MatrixFlow/actions/runs/52110738581) | 12 |
| Cache Hunter C | [52110844804](https://github.com/pirateal/MatrixFlow/actions/runs/52110844804) | 1 |
| **Total** | **Three concurrent runs** | **20** |

A/B enter their 45-minute retention step only when the candidate script confirms Intel Xeon 6975P-C and exactly 480 MiB of deduplicated L3. C uses the same strict model/capacity rule and performs a 256 MiB cache workload while waiting. At the audit snapshot, all 20 candidate jobs were in their respective qualified retention/benchmark steps.

**Simultaneous evidence at the audit snapshot:**

- active exact-target jobs: **20**
- unique GitHub runner IDs: **20**, with no duplicates
- latest candidate start: 12:50:51 UTC
- audit observation: 12:51:43.771 UTC
- common active overlap lower bound: **52.771 seconds**
- aggregate VM-visible L3: **9,600 MiB = 9.375 GiB = 10,066,329,600 bytes**

This is a true simultaneous active set, not 20 machines accumulated across different times. The full per-runner IDs, job IDs, timestamps and interpretation are recorded in [XEON_6975PC_20_RUNNER_ACQUISITION.md](XEON_6975PC_20_RUNNER_ACQUISITION.md).

**Important qualification:** the 20 runners were assembled across three workflow runs; none of the three per-run coordinators independently reports a 20-worker cohort. The aggregate was verified by joining the three GitHub Actions job lists, selecting only jobs in their strict-match hold steps, and proving 20 unique runner IDs were active in the same API snapshot.

The run C workflow was designed to collect 20 matches inside its own run; it contributed one exact worker to the combined global set. Its local coordinator may therefore fail its own 20-in-one-run assertion even though the cross-run target was reached. This does not invalidate the 20-runner aggregate.

## Concurrency-limit interpretation

Official GitHub documentation currently lists the following total concurrency limits for standard GitHub-hosted jobs:

| GitHub plan | Documented total concurrent standard jobs |
|---|---:|
| Free | 20 |
| Pro | 40 |
| Team | 60 |
| Enterprise | 500 |

Source: [GitHub Actions limits — Job concurrency limits for GitHub-hosted runners](https://docs.github.com/en/actions/reference/limits).

The 20-job account-wide concurrency observed during the Cache Hunter + llama.cpp RPC overlap matches the documented Free-plan limit. However, this experiment and the connected repository tools do not reveal the account's billing plan. Other concurrent workflows can also consume the same shared capacity. Therefore:

- Treat 20 as the **observed effective concurrency boundary under this workload**, not a confirmed plan entitlement.
- A clean 21-candidate cohort, run after the four RPC jobs finish, will establish whether Cache Hunter alone can use 20 candidates concurrently.
- If the account's actual tier allows more than 20, repeat with a bounded 32- or 40-candidate batch, depending on the tier and support-confirmed concurrency.
- GitHub documents that concurrency limits may be increased by contacting Support.

## Interpretation and limits

1. **Visible L3 is not proof of dedicated physical cache.** The runner reports describe cache topology visible inside each VM. They do not establish which physical host/cache domains underlie those VMs or prove physical independence.
2. **The caches are local domains, not a unified shared cache.** A MatrixFlow worker on one VM cannot load another VM's L3 directly. Cross-worker data movement still uses the communication fabric and network.
3. **A capacity sum is not a performance result.** Before using these resources for MatrixFlow computation, benchmark useful cache-resident working sets, random/sequential latency, bandwidth, data replication, and network transfer cost.
4. **Historical inventory is not simultaneous capacity.** In particular, the 21-candidate result's 3,156 MiB total is split across two acquisition waves.
5. **Use normal Actions limits and finite jobs.** Experiments should remain bounded development/testing workloads. Do not attempt to bypass GitHub scheduling, concurrency, or usage controls.

## Recommended next experiment

Use the acquired 20-runner set for a bounded MatrixFlow distributed cache workload and verify actual L3-resident working sets, per-runner cache latency/bandwidth, and inter-runner transfer overhead. Do not infer performance from capacity alone. The current A/B/C matrices also have queued candidates; they do not share a single global stop condition, so stop unnecessary additional acquisition once the required measurement window has been captured.

---
**Conclusion:** MatrixFlow has now verified **20 simultaneously active Intel Xeon 6975P-C runner VMs**, each reporting exactly **480 MiB L3**, across three workflow runs. The aggregate is **9.375 GiB of VM-visible L3**. The account's effective 20-job concurrency boundary was observed in these experiments, but the account's billing tier remains unverified. The 64 GiB target remains a longer-term feasibility question, not an achieved result.
