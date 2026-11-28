#!/usr/bin/env python3
"""Overlay a generated BitwiseAnd L-C-S case with real Llama packed data.

The software preprocessing performed here is intentionally limited to the
confirmed div.Scalar lowering:

    bitwise_input = packed_uint32 >> shift

RTL receives bitwise_input and computes:

    output = bitwise_input & mask
"""

import argparse
import json
import os
import struct

import numpy as np


WORD_BYTES = 16
UR_BANK_WORDS = 256


def write_hex(path: str, data: bytes) -> None:
    if len(data) % WORD_BYTES:
        raise ValueError(f"{path}: byte count is not 16-byte aligned")
    with open(path, "w", encoding="ascii") as stream:
        for offset in range(0, len(data), WORD_BYTES):
            stream.write(data[offset : offset + WORD_BYTES][::-1].hex() + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--base-word", type=int, required=True)
    parser.add_argument("--words-per-smc", type=int, default=255)
    parser.add_argument("--num-smc", type=int, default=8)
    parser.add_argument("--shift", type=int, default=4)
    parser.add_argument("--mask", type=lambda value: int(value, 0), default=0xF)
    args = parser.parse_args()

    packed = np.fromfile(args.packed, dtype="<u4")
    if packed.nbytes % WORD_BYTES:
        raise ValueError("packed input is not aligned to a 128-bit word")
    shifted = np.right_shift(packed, np.uint32(args.shift))
    total_words = packed.nbytes // WORD_BYTES

    meta_path = os.path.join(args.case, "meta_v3.json")
    with open(meta_path, encoding="utf-8") as stream:
        meta = json.load(stream)

    ports = {entry["name"]: entry for entry in meta["inputs"]}
    input_port = ports["input"]
    other_port = ports["other"]
    out_words = int(meta["out_words"])
    if out_words != args.words_per_smc:
        raise ValueError(
            f"generated out_words={out_words}, expected {args.words_per_smc}"
        )

    input_base = int(input_port["byte_base"])
    other_base = int(other_port["byte_base"])
    hbm_size = max(
        input_base + args.words_per_smc * WORD_BYTES,
        other_base + int(other_port["words"]) * WORD_BYTES,
    )
    scalar_word = struct.pack("<4I", *([args.mask] * 4))

    for smc in range(args.num_smc):
        first_word = args.base_word + smc * args.words_per_smc
        first_lane = first_word * 4
        lane_count = args.words_per_smc * 4

        input_lanes = np.zeros(lane_count, dtype="<u4")
        available = max(0, min(lane_count, shifted.size - first_lane))
        if available:
            input_lanes[:available] = shifted[first_lane : first_lane + available]

        input_bytes = input_lanes.tobytes()
        golden_lanes = np.bitwise_and(input_lanes, np.uint32(args.mask))
        golden_bytes = golden_lanes.tobytes()

        hbm = bytearray(hbm_size)
        hbm[input_base : input_base + len(input_bytes)] = input_bytes
        hbm[other_base : other_base + WORD_BYTES] = scalar_word

        hbm_path = os.path.join(
            args.case, "hbm_init", f"memory_init{smc + 1}.hex"
        )
        write_hex(hbm_path, bytes(hbm))

        golden = golden_bytes + bytes(
            (UR_BANK_WORDS - args.words_per_smc) * WORD_BYTES
        )
        golden_path = os.path.join(
            args.case,
            f"smc_{smc}",
            "output_bank",
            f"bank{meta['out_bank']}_final.hex",
        )
        write_hex(golden_path, golden)

    manifest = {
        "source": os.path.realpath(args.packed),
        "source_shape": [64, 1536],
        "source_dtype": "int32",
        "source_words": total_words,
        "base_word": args.base_word,
        "words_per_smc": args.words_per_smc,
        "num_smc": args.num_smc,
        "software_preprocess": f"uint32 >> {args.shift}",
        "rtl_operation": f"bitwise_and.Scalar(mask=0x{args.mask:x})",
    }
    with open(
        os.path.join(args.case, "llama_bitwise_manifest.json"),
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")

    print(
        f"[overlay] base_word={args.base_word} words={args.words_per_smc}x"
        f"{args.num_smc} source_words={total_words}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
