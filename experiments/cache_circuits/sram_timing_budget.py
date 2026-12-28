#!/usr/bin/env python3
"""Calculate conservative local-reference-clock waits for an async SRAM profile."""
from __future__ import annotations
import argparse
import json
import math
from dataclasses import asdict, dataclass

@dataclass(frozen=True)
class SramTiming:
    part: str
    read_cycle_ns: float
    address_access_ns: float
    ce_access_ns: float
    oe_access_ns: float
    write_cycle_ns: float
    ce_to_write_end_ns: float
    address_setup_to_write_end_ns: float
    we_pulse_oe_high_ns: float
    we_pulse_oe_low_ns: float
    data_setup_to_write_end_ns: float

ISSI_61WV5128_BLL_10 = SramTiming(
    part="ISSI IS61WV5128BLL-10TLI",
    read_cycle_ns=10.0,
    address_access_ns=10.0,
    ce_access_ns=10.0,
    oe_access_ns=4.5,
    write_cycle_ns=10.0,
    ce_to_write_end_ns=8.0,
    address_setup_to_write_end_ns=8.0,
    we_pulse_oe_high_ns=8.0,
    we_pulse_oe_low_ns=10.0,
    data_setup_to_write_end_ns=6.0,
)

def ceil_cycles(ns: float, ref_mhz: float) -> int:
    if ns <= 0 or ref_mhz <= 0:
        raise ValueError("timing and reference frequency must be positive")
    return max(1, math.ceil(ns * ref_mhz / 1000.0))

def calculate(profile: SramTiming, ref_mhz: float, guard_ns: float) -> dict:
    if guard_ns < 0:
        raise ValueError("guard_ns cannot be negative")
    read_base = max(profile.read_cycle_ns, profile.address_access_ns,
                    profile.ce_access_ns, profile.oe_access_ns)
    # This MatrixFlow bus wrapper holds OE# high during writes, so use tPWE1.
    write_base = max(profile.write_cycle_ns, profile.ce_to_write_end_ns,
                     profile.address_setup_to_write_end_ns,
                     profile.we_pulse_oe_high_ns,
                     profile.data_setup_to_write_end_ns)
    read_total = read_base + guard_ns
    write_total = write_base + guard_ns
    read_cycles = ceil_cycles(read_total, ref_mhz)
    write_cycles = ceil_cycles(write_total, ref_mhz)
    ref_period_ns = 1000.0 / ref_mhz
    return {
        "schema": "matrixflow-sram-completion-budget-v1",
        "part_profile": profile.part,
        "reference_clock_mhz": ref_mhz,
        "reference_period_ns": ref_period_ns,
        "guard_ns": guard_ns,
        "read": {
            "limiting_datasheet_parameter_ns": read_base,
            "required_minimum_ns_with_guard": read_total,
            "minimum_timer_cycles": read_cycles,
            "rounded_timer_ns": read_cycles * ref_period_ns,
        },
        "write": {
            "limiting_datasheet_parameter_ns": write_base,
            "required_minimum_ns_with_guard": write_total,
            "minimum_timer_cycles": write_cycles,
            "rounded_timer_ns": write_cycles * ref_period_ns,
            "write_oe_level": "HIGH",
        },
        "synchronizer_and_state_machine_note":
            "The RTL guard adds request-toggle synchronisation and a timer-start state before counting the selected wait cycles. End-to-end delay is therefore longer than the rounded timer interval.",
        "source_timing": asdict(profile),
        "limitations": [
            "This budget is a digital timing calculation, not a board timing closure result.",
            "PCB flight time, DQ loading, receiver setup/hold, level translators, clock tolerance, jitter and voltage/temperature margins must be added for a real design.",
            "The SRAM data-valid event is synthesized by the local guard; it is not a pin provided by the SRAM.",
        ],
    }

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-mhz",type=float,default=100.0)
    p.add_argument("--guard-ns",type=float,default=10.0)
    p.add_argument("--json",default=None)
    args=p.parse_args()
    result=calculate(ISSI_61WV5128_BLL_10,args.ref_mhz,args.guard_ns)
    rendered=json.dumps(result,indent=2)
    print(rendered)
    if args.json:
        from pathlib import Path
        out=Path(args.json)
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(rendered+"\n",encoding="utf-8")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
