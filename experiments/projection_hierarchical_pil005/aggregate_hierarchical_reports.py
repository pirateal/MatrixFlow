#!/usr/bin/env python3
"""Validate paired x86-64/ARM64 PIL-005 shards and write aggregate reports."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
from typing import Any

EXPECTED = {("x86_64", 0), ("x86_64", 1), ("aarch64", 0), ("aarch64", 1)}

def close(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
    return a == b

def compare_worker_graph(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    errors = []
    for key in ("entities", "clusters", "seed", "cross_edge_fraction_pct"):
        if not close(a[key], b[key]):
            errors.append(f"{key} differs: {a[key]} != {b[key]}")
    checks = {
        "flat": ("known_top1_pct", "candidate_scan_mean", "path_exact"),
        "hierarchical": ("known_top1_pct", "router_top1_pct", "candidate_scan_mean",
            "estimated_bytes_accessed_per_query", "field_dim_per_cluster", "local_field_bytes",
            "router_bytes", "cluster_directory_bytes", "escape_index_bytes",
            "hierarchical_total_bytes", "flat_budget_bytes", "path_exact"),
        "sparse_exact_baseline": ("known_top1_pct", "candidate_scan_mean", "bytes")}
    for section, keys in checks.items():
        for key in keys:
            if not close(a[section][key], b[section][key]):
                errors.append(f"{section}.{key} differs: {a[section][key]} != {b[section][key]}")
    if a["shared_entity_codebook_bytes"] != b["shared_entity_codebook_bytes"]:
        errors.append("shared entity codebook bytes differ")
    return errors

def avg(values: list[float]) -> float:
    return sum(values) / len(values)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reports = {}
    for path in sorted(args.input_dir.glob("pil005-*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("schema") != "matrixflow.pil005.hierarchical.v1":
            raise SystemExit(f"unexpected schema in {path}")
        key = (report["arch"], int(report["shard"]))
        if key in reports:
            raise SystemExit(f"duplicate worker report: {key}")
        reports[key] = report
    if set(reports) != EXPECTED:
        raise SystemExit(f"expected reports {sorted(EXPECTED)}, received {sorted(reports)}")

    parity_errors = []
    for shard in (0, 1):
        left, right = reports[("x86_64", shard)], reports[("aarch64", shard)]
        lg = {(g["entities"], g["clusters"]): g for g in left["graphs"]}
        rg = {(g["entities"], g["clusters"]): g for g in right["graphs"]}
        if set(lg) != set(rg):
            parity_errors.append(f"shard {shard}: configuration sets differ")
            continue
        for config in sorted(lg):
            parity_errors.extend(
                f"shard {shard} {config}: {e}" for e in compare_worker_graph(lg[config], rg[config]))
    if parity_errors:
        raise SystemExit("cross-architecture parity failed:\n" + "\n".join(parity_errors[:40]))

    aggregated = []
    configs = sorted({(g["entities"], g["clusters"]) for r in reports.values() for g in r["graphs"]})
    for entities, clusters in configs:
        sg = {}
        for shard in (0, 1):
            sg[shard] = next(g for g in reports[("x86_64", shard)]["graphs"]
                if g["entities"] == entities and g["clusters"] == clusters)
        x86 = [next(g for g in reports[("x86_64", s)]["graphs"] if
                    (g["entities"], g["clusters"]) == (entities, clusters)) for s in (0, 1)]
        arm = [next(g for g in reports[("aarch64", s)]["graphs"] if
                    (g["entities"], g["clusters"]) == (entities, clusters)) for s in (0, 1)]
        f = [sg[s]["flat"] for s in (0, 1)]
        h = [sg[s]["hierarchical"] for s in (0, 1)]
        sparse = [sg[s]["sparse_exact_baseline"] for s in (0, 1)]
        mean = lambda blocks, key: avg([float(b[key]) for b in blocks])
        fp = {f"{d}_hop_exact_pct": mean([g["path_exact"] for g in f], f"{d}_hop_exact_pct")
              for d in (1, 2, 3, 4)}
        hp = {f"{d}_hop_exact_pct": mean([g["path_exact"] for g in h], f"{d}_hop_exact_pct")
              for d in (1, 2, 3, 4)}
        row = {
            "entities": entities, "clusters": clusters,
            "flat": {
                "known_top1_pct": mean(f, "known_top1_pct"),
                "candidate_scan_mean": mean(f, "candidate_scan_mean"),
                "estimated_bytes_accessed_per_query": mean(f, "estimated_bytes_accessed_per_query"),
                "median_batch_ms_x86_64": mean([g["flat"] for g in x86], "median_batch_ms"),
                "median_batch_ms_aarch64": mean([g["flat"] for g in arm], "median_batch_ms"),
                "path_exact": fp},
            "hierarchical": {
                "known_top1_pct": mean(h, "known_top1_pct"),
                "router_top1_pct": mean(h, "router_top1_pct"),
                "candidate_scan_mean": mean(h, "candidate_scan_mean"),
                "estimated_bytes_accessed_per_query": mean(h, "estimated_bytes_accessed_per_query"),
                "median_batch_ms_x86_64": mean([g["hierarchical"] for g in x86], "median_batch_ms"),
                "median_batch_ms_aarch64": mean([g["hierarchical"] for g in arm], "median_batch_ms"),
                "field_dim_per_cluster": h[0]["field_dim_per_cluster"],
                "local_field_bytes": h[0]["local_field_bytes"], "router_bytes": h[0]["router_bytes"],
                "cluster_directory_bytes": h[0]["cluster_directory_bytes"],
                "escape_index_bytes": h[0]["escape_index_bytes"],
                "hierarchical_total_bytes": h[0]["hierarchical_total_bytes"],
                "flat_budget_bytes": h[0]["flat_budget_bytes"],
                "budget_slack_bytes": h[0]["budget_slack_bytes"], "path_exact": hp},
            "sparse_exact_baseline": {
                "known_top1_pct": mean(sparse, "known_top1_pct"),
                "median_batch_ms_x86_64": mean([g["sparse_exact_baseline"] for g in x86], "median_batch_ms"),
                "median_batch_ms_aarch64": mean([g["sparse_exact_baseline"] for g in arm], "median_batch_ms"),
                "bytes": sparse[0]["bytes"]},
            "shared_entity_codebook_bytes": sg[0]["shared_entity_codebook_bytes"]}
        row["candidate_scan_reduction_pct"] = (
            1.0 - row["hierarchical"]["candidate_scan_mean"] /
            row["flat"]["candidate_scan_mean"]) * 100.0
        aggregated.append(row)

    payload = {
        "schema": "matrixflow.pil005.hierarchical.aggregate.v1", "status": "PASS",
        "workers": [{"arch": a, "shard": s, "seed": reports[(a, s)]["seed"]}
                    for a, s in sorted(EXPECTED)],
        "cross_architecture_discrete_parity": "PASS",
        "configuration_count": len(aggregated), "results": aggregated,
        "limitations": [
            "Synthetic clustered permutation graphs; not natural-language reasoning.",
            "Cross-cluster edges use a compact exact escape index charged to the same architecture-specific budget.",
            "Entity codebook bytes are shared by flat and hierarchical methods and reported separately.",
            "Bytes accessed are analytical estimates, not hardware performance counters.",
            "Sparse exact adjacency is a separate representation baseline, not an equal-budget projection field.",
            "CPU-only execution; no GPU, CUDA, or physical photonic hardware."]}
    lines = [
        "# PIL-005 — Hierarchical Projection Memory Results", "",
        "**Hypercluster qualification: PASS** — four CPU workers (two deterministic seeds on x86-64 and ARM64) and cross-architecture discrete parity validated.", "",
        "## Retrieval and scan results", "",
        "| Entities | Clusters | Flat top-1 | Hierarchical top-1 | Router top-1 | Flat candidates/query | Hierarchical candidates/query | Scan reduction |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aggregated:
        h = r["hierarchical"]
        lines.append(f"| {r['entities']:,} | {r['clusters']} | {r['flat']['known_top1_pct']:.1f}% | "
            f"{h['known_top1_pct']:.1f}% | {h['router_top1_pct']:.1f}% | "
            f"{r['flat']['candidate_scan_mean']:.1f} | {h['candidate_scan_mean']:.1f} | "
            f"{r['candidate_scan_reduction_pct']:.1f}% |")
    lines += ["", "## Retrieval latency and estimated data movement", "",
        "Batch latency is the median of two measured repeats for 32 queries (8 source queries per relation). Byte counts are analytical access estimates, not measured memory-bus traffic.", "",
        "| Entities | Clusters | Flat batch x86-64 | Hierarchical batch x86-64 | Flat batch ARM64 | Hierarchical batch ARM64 | Flat bytes/query | Hierarchical bytes/query |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aggregated:
        lines.append(f"| {r['entities']:,} | {r['clusters']} | {r['flat']['median_batch_ms_x86_64']:.2f} ms | "
            f"{r['hierarchical']['median_batch_ms_x86_64']:.2f} ms | "
            f"{r['flat']['median_batch_ms_aarch64']:.2f} ms | "
            f"{r['hierarchical']['median_batch_ms_aarch64']:.2f} ms | "
            f"{r['flat']['estimated_bytes_accessed_per_query']:.0f} B | "
            f"{r['hierarchical']['estimated_bytes_accessed_per_query']:.0f} B |")
    lines += ["", "## Memory budget", "",
        "Every hierarchical configuration reserves the same architecture-specific byte budget as the flat projection field. The hierarchical total includes local projection fields, router signatures, a one-byte-per-entity cluster directory, and a 12-byte-per-edge exact escape index. Unused bytes are reported as slack. The common entity codebook (including router prefixes) is reported separately.", "",
        "| Entities | Clusters | Flat budget | Local fields | Router | Directory | Escape index | Hierarchical total | Slack |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aggregated:
        h = r["hierarchical"]
        lines.append(f"| {r['entities']:,} | {r['clusters']} | {h['flat_budget_bytes']:,} B | "
            f"{h['local_field_bytes']:,} B | {h['router_bytes']:,} B | "
            f"{h['cluster_directory_bytes']:,} B | {h['escape_index_bytes']:,} B | "
            f"{h['hierarchical_total_bytes']:,} B | {h['budget_slack_bytes']:,} B |")
    lines += ["", "## Multi-hop exact paths", "",
        "| Entities | Clusters | Flat 2-hop | Flat 3-hop | Flat 4-hop | Hierarchical 2-hop | Hierarchical 3-hop | Hierarchical 4-hop |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aggregated:
        fp, hp = r["flat"]["path_exact"], r["hierarchical"]["path_exact"]
        lines.append(f"| {r['entities']:,} | {r['clusters']} | {fp['2_hop_exact_pct']:.1f}% | "
            f"{fp['3_hop_exact_pct']:.1f}% | {fp['4_hop_exact_pct']:.1f}% | "
            f"{hp['2_hop_exact_pct']:.1f}% | {hp['3_hop_exact_pct']:.1f}% | "
            f"{hp['4_hop_exact_pct']:.1f}% |")
    lines += ["", "## Interpretation and limits", "",
        "- This is a hybrid hierarchy: the router selects a source cluster; an intra-cluster edge is read from that cluster's projection field; a cross-cluster edge is returned through the exact escape index.",
        "- The escape index is not free metadata: every entry is charged at 12 bytes and reduces the local projection field allocation.",
        "- Candidate-scan and byte-access figures are analytical estimates, not L1/L2/L3 hardware counters. Runtime is separately measured on both CPU architectures.",
        "- The exact sparse adjacency baseline is a separate representation and is not forced into the projection-field budget.",
        "- Synthetic clustered permutation graphs do not establish general intelligence, open-vocabulary inference, or physical photonic acceleration.",
        "- Path metrics use 8 start entities per seed, so treat them as a small pilot sample.", ""]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pil005-summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "pil005-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"PASS: {len(reports)} worker reports, {len(aggregated)} configurations, x86-64/ARM64 parity")

if __name__ == "__main__":
    main()
