"""Summarize flattened RtoVR netlists from the abc -lut 6 flow in INTtoFP_RtoVR.md."""

import argparse
from collections import Counter
import json
from pathlib import Path


def measure(path):
    with path.open(encoding="utf-8") as stream:
        module = json.load(stream)["modules"]["RtoVR"]

    pins = Counter()
    luts = {}
    registers = 0
    for cell in module["cells"].values():
        ports = cell["connections"]
        if cell["type"] == "$lut":
            luts[ports["Y"][0]] = ports["A"]
            pins.update(ports["A"])
        elif cell["type"].startswith("$_DFF"):
            registers += 1
            pins.update(ports["D"])
            pins.update(ports.get("E", []))
    if not luts or not registers:
        raise ValueError(f"{path} needs flattened, LUT-mapped RtoVR cells")

    # Each 7-bit CRU word contains a valid bit followed by six selector bits.
    raw = module["ports"]["cru_rtovr"]["bits"]
    selectors = [bit for index, bit in enumerate(raw) if index % 7]
    controls = set(raw)
    while True:
        decoded = {out for out, inputs in luts.items()
                   if out not in controls and all(bit in controls for bit in inputs)}
        if not decoded:
            break
        controls.update(decoded)

    print(f"{path.name}: LUTs={len(luts)} FFs={registers} "
          f"control_pins={sum(pins[bit] for bit in controls)} "
          f"max_control={max(pins[bit] for bit in controls)} "
          f"max_selector_input={max(pins[bit] for bit in selectors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("netlists", type=Path, nargs="+")
    for netlist in parser.parse_args().netlists:
        measure(netlist)
