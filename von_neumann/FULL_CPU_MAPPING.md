# Full unified-memory CPU mapping results

## Latest full-CPU sweep with external-backend interface ports

**Run:** [GitHub Actions #51750638044](https://github.com/pirateal/MatrixFlow/actions/runs/51750638044)  
**Source branch:** `mf-cpu-v1-memory-backend-v1`  
**Commit:** `13568690b69930ff463929dda372a360a9d2f67d`  
**Library:** pinned Nangate45 typical Liberty, Yosys/ABC technology mapping  
**Configuration:** `USE_EXTERNAL_MEMORY=0` (internal inferred memory selected), `ALU_LAYOUT=4`; the external request/ready ports are present in the top-level interface but the internal array is the selected backend.

The full CPU was mapped across RF_LAYOUT 0–3 and fetch fusion off/on. Each area and timing configuration was repeated twice and required exact repeatability. The CPU run completed 55/55 RTL/synthesis steps and 11/11 Python-reference steps.

| RF layout | Fetch fusion | Mapped area | ABC delay (ps) |
|---:|:---:|---:|---:|
| 0 — conventional word-major | off | 35735.238 | 1009.39 |
| 0 — conventional word-major | on | 35818.762 | 998.39 |
| 1 — bit-plane variable-index | off | 35605.164 | 1172.92 |
| 1 — bit-plane variable-index | on | 35634.956 | 1222.52 |
| 2 — bit-plane one-hot masked-OR | off | 35509.670 | 1026.88 |
| 2 — bit-plane one-hot masked-OR | on | 35575.904 | 1078.89 |
| 3 — word-major one-hot masked-OR | off | 35489.454 | 1099.54 |
| 3 — word-major one-hot masked-OR | on | 35541.324 | 1104.26 |

## Pareto interpretation

Across all eight configurations, four are non-dominated in the area/delay plane:

- RF_LAYOUT=0, fusion on: lowest estimated delay (998.39 ps), area 35818.762.
- RF_LAYOUT=0, fusion off: 1009.39 ps, area 35735.238.
- RF_LAYOUT=2, fusion off: 1026.88 ps, area 35509.670.
- RF_LAYOUT=3, fusion off: lowest mapped area (35489.454), 1099.54 ps.

Within each fetch policy:

- **Fusion off:** layout 0 is fastest (1009.39 ps); layout 3 is smallest (35489.454). Layout 2 is only 20.216 area units (about 0.057%) above layout 3 and is 72.66 ps faster.
- **Fusion on:** layout 0 is fastest (998.39 ps); layout 3 is smallest (35541.324). Layout 2 is a middle point (35575.904 area, 1078.89 ps).

The compile-time AUTO choice (layout 2 without fusion, layout 3 with fusion) is an area-oriented compromise, not the fastest choice in either mode. Keep layouts 0–3 selectable.

## Earlier baseline sweep

The earlier no-external-port CPU mapping snapshot is preserved in historical run [#51745788449](https://github.com/pirateal/MatrixFlow/actions/runs/51745788449), source commit `35778e4a4c6c0f97a129b00dba8edcd494fb5a7b`. Its area/delay values should not be mixed with the newer table because the CPU top-level RTL changed to add backend request/response ports and a backend selection path.

## Method and limitations

The sweep uses the same RTL source set, pinned Nangate45 typical Liberty, Yosys passes, `INV_X1` input driver, 1.0 fF output load and ABC delay target. Area and constrained timing mappings are repeated and compared exactly; the generated full-CPU mapping artifact is uploaded by the CPU workflow.

These are pre-layout Yosys/ABC technology-mapping estimates, not placed-and-routed STA, FPGA LUT/FF/BRAM fit, physical clock frequency, power, energy or measured silicon PPA. The 256 × 16-bit internal behavioral memory maps to standard-cell logic, not a compiled SRAM macro. External-memory mode still needs a target-specific SRAM/BRAM implementation, timing/latency adaptation, and physical verification.