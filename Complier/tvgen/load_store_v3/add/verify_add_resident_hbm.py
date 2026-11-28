#!/usr/bin/env python3
"""Bit-exact DDR checker for dense resident LLaMA aten::add.Tensor cases."""
import os
import sys
import numpy as np


def load_hex(path, dtype):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if len(line) == 32:
                rows.append(np.frombuffer(bytes.fromhex(line)[::-1], dtype=dtype))
    return np.concatenate(rows) if rows else np.zeros(0, dtype=dtype)


def main(argv):
    if len(argv) != 13:
        print("usage: SNAP KIND BASE M TOKENS_PER_MICRO NUM_SMC TOTAL RETURN TILE_LOG SIM_INDEX IN_WORDS OTHER_WORDS")
        return 2
    snap, kind, base, micro_tiles, tpm, smcs, total, ret_path, tile_log, sim_index, in_words, other_words = argv[1:]
    base, micro_tiles, tpm, smcs, total, sim_index, in_words, other_words = map(
        int, (base, micro_tiles, tpm, smcs, total, sim_index, in_words, other_words))
    out_base = micro_tiles * in_words + micro_tiles * other_words + 16
    dtype = "<f2" if kind == "rope" else "<f4"
    ret = np.memmap(ret_path, dtype=dtype, mode="r")
    bits_dtype = np.uint16 if kind == "rope" else np.uint32
    passed = failed = exact = bad = 0
    with open(tile_log, "a") as log:
        log.write("# ADD resident sim=%d kind=%s base=%d M=%d tpm=%d\n" %
                  (sim_index, kind, base, micro_tiles, tpm))
        for smc in range(smcs):
            image = os.path.join(snap, "base%d_smc%d.hex" % (base, smc))
            if not os.path.exists(image):
                print("[verify] missing snapshot: %s" % image)
                return 2
            hbm = load_hex(image, dtype)
            for tile in range(micro_tiles):
                out0 = (out_base + tile * in_words) * (8 if kind == "rope" else 4)
                rtl_tile = hbm[out0:out0 + in_words * (8 if kind == "rope" else 4)]
                # epsilon is spatially distributed across SMCs in one
                # micro-tile; unlike residual/RoPE, `tpm` is its per-SMC
                # vector length, not a temporal lane count.
                for lane in range(1 if kind == "epsilon" else tpm):
                    token = base + tile * tpm + lane
                    if token >= total:
                        continue
                    if kind == "residual":
                        expected = ret[token * 4096 + smc * 512: token * 4096 + (smc + 1) * 512]
                        actual = rtl_tile[lane * 512:(lane + 1) * 512]
                    elif kind == "rope":
                        expected = ret[token * 2048 + smc * 256: token * 2048 + (smc + 1) * 256]
                        actual = rtl_tile[lane * 256:(lane + 1) * 256]
                    else:
                        # epsilon's one resident micro tile partitions its
                        # [1147] vector contiguously across eight SMCs.
                        start = base + smc * tpm
                        expected = ret[start:min(start + tpm, total)]
                        actual = rtl_tile[:len(expected)]
                    n = min(len(actual), len(expected))
                    mismatches = int(np.count_nonzero(actual[:n].view(bits_dtype) != expected[:n].view(bits_dtype)))
                    if n != len(expected):
                        mismatches += abs(len(expected) - n)
                    status = "PASS" if mismatches == 0 else "FAIL"
                    log.write("smc=%d tile=%d token=%d elems=%d bad=%d %s\n" %
                              (smc, tile, token, n, mismatches, status))
                    if mismatches:
                        failed += 1
                    else:
                        passed += 1
                    exact += n - mismatches if mismatches <= n else 0
                    bad += mismatches
                    if kind == "epsilon":
                        break
    print("[verify] Add resident kind=%s base=%d M=%d exact=%d bad=%d tiles: PASS=%d FAIL=%d" %
          (kind, base, micro_tiles, exact, bad, passed, failed))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
