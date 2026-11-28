"""lm_head (matmul_nt_f16 1x4096 @ 4096x32000 -> f32[32000]) 单算子板测.

字节布局 (2026-10-24 指令解码 + 10-27 验证与 jabari hex 互逆恒等):
  x:  gr_base=0x0,     k-tile t (16 个) 基址 t*0x8000; 每 SMC 64B 在 +k*0x1000
      x_hbm[t][k][j]   = x[t*256 + k*32 + j]          (j=0..31)
  W:  gr_base=0x10000000, 轮 r (500) k-tile t (16) 基址 r*0x80000+t*0x8000;
      每 SMC 4KB 在 +k*0x1000; 每 SMC 256k x 8n:
      w_hbm[r][t][k][kl*8+nl] = W[t*256+kl][r*64 + k*8 + nl]
  out: 0x70000000, 轮 r 在 +r*0x100; 每 SMC 32B(8 f32) 在 +k*0x20:
      out[r*64 + k*8 + lane]

逻辑配对 (2026-10-27 单热探针定案, 取代原 H1/k-major 假设——该假设下
自造数据 golden 与板上输出不相关; 真实配对为位级重排):
  out_slot(k,lane) = sum_p xb[p] * wb[G(p)+(3-lane)%8, k*8+nu(p)]
  G(p)  = 256*(p>>8) + 32*(p&7) + 16*((p>>4)&1) + 8*((p>>7)&1)
  nu(p) = 7 - ((p>>3)&1) - 2*((p>>5)&1) - 4*((p>>6)&1)
  (p = x 逻辑位置 t*256+k_x*32+j; wb 行列 = w_round_image 逻辑索引)
  => x 恒等喂入; 逻辑 W (4096,64) 预置换 [_LMH_P_INV, _LMH_N_OUT]
     (board_runners.py 同源定义) 后经 w_round_image 填充即得正确
     matmul; read_out 自然序 = 逻辑序。证据: _lmhead_probe2.py 256
     点残差 0; _lmhead_analyze.py 以 jabari 字节预测 bank7 golden
     4 轮 max|err|~5e-5。

case 结构: 16500 stages = 500 轮 x (16 装载 + 16 compute + 1 store).
golden: out = f32(x_f16) @ f32(W_f16), fp32 累加; 与板上 addtree 的求和
次序不同, 不做位精确, 判 |err| <= atol + rtol*|g|.

用法:
  python test_u280_lmhead_board.py IQ/lmhead_matmul_nt_f16            # 全量 500 轮
  python test_u280_lmhead_board.py IQ/lmhead_matmul_nt_f16 --rounds 2 # 前 2 轮快测
  python test_u280_lmhead_board.py IQ/lmhead_matmul_nt_f16 --probe map # 映射探针(1轮)
  python test_u280_lmhead_board.py IQ/lmhead_matmul_nt_f16 \
      --jabari /path/to/jabari/case [--rounds N]   # 官方数据+golden
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from u280 import U280, _CaseEntry  # noqa: E402

NUM_SMC = 8
K_DIM = 4096
N_DIM = 32000
ROUNDS = 500
KTILES = 16
OUT_PER_ROUND = 64
STAGES_PER_ROUND = 33

X_BASE, X_TILE_STRIDE, X_SMC_INTLV = 0x0, 0x8000, 0x1000
W_BASE, W_ROUND_STRIDE, W_TILE_STRIDE, W_SMC_INTLV = (
    0x10000000, 0x80000, 0x8000, 0x1000)
OUT_BASE, OUT_ROUND_STRIDE, OUT_SMC_INTLV = 0x70000000, 0x100, 0x20
DMA_ALIGN = 0x1000


def align_up(n, a=DMA_ALIGN):
    return (n + a - 1) // a * a


def ftz_f16(x):
    """f16 非规格输入刷 +-0 (板上乘法器 FTZ 实证)."""
    x = np.asarray(x, dtype="<f2")
    sub = (np.abs(x) < 2 ** -14) & (x != 0)
    if sub.any():
        x = x.copy()
        x[sub] = 0.0
    return x


def x_image(x):
    """x (4096,) f16 -> HBM 镜像 (per-tile 8 次 64B 写的合并 bytearray)."""
    span = (KTILES - 1) * X_TILE_STRIDE + (NUM_SMC - 1) * X_SMC_INTLV + 64
    img = bytearray(span)
    for t in range(KTILES):
        for k in range(NUM_SMC):
            sl = x[t * 256 + k * 32: t * 256 + k * 32 + 32]
            off = t * X_TILE_STRIDE + k * X_SMC_INTLV
            img[off:off + 64] = sl.astype("<f2").tobytes()
    return X_BASE, bytes(img)


def w_round_image(w_r):
    """w_r (4096, 64) f16 -> 一轮 512KB HBM 镜像."""
    img = bytearray(W_ROUND_STRIDE)
    for t in range(KTILES):
        for k in range(NUM_SMC):
            # 该 SMC 的 8 列: n = k*8+nl; k 行: kl -> k-major
            block = w_r[t * 256:(t + 1) * 256, k * 8:(k + 1) * 8]  # (256, 8)
            off = t * W_TILE_STRIDE + k * W_SMC_INTLV
            img[off:off + 0x1000] = block.astype("<f2").tobytes()
    return img


def read_out(u, n_rounds):
    n = n_rounds * OUT_PER_ROUND
    img = u.c2h(OUT_BASE, align_up(n_rounds * OUT_ROUND_STRIDE))
    out = np.zeros(n, dtype="<f4")
    for r in range(n_rounds):
        for k in range(NUM_SMC):
            off = r * OUT_ROUND_STRIDE + k * OUT_SMC_INTLV
            out[r * 64 + k * 8: r * 64 + k * 8 + 8] = \
                np.frombuffer(img[off:off + 32], dtype="<f4")
    return out, img


def sub_handle(u, ent, n_stages):
    nh = u._next_case_handle
    u._next_case_handle += 1
    u._case_registry[nh] = _CaseEntry(
        case_dir=ent.case_dir, subq=ent.subq,
        stages=tuple(ent.stages[:n_stages]),
        ldb_axi=ent.ldb_axi, stb_axi=ent.stb_axi)
    return nh


def gen_x(rng):
    return ftz_f16(rng.standard_normal(K_DIM).astype("<f2"))


def gen_w_round(rng):
    return ftz_f16(rng.standard_normal((K_DIM, OUT_PER_ROUND)).astype("<f2"))


def run_verify(u, case_dir, n_rounds, seed):
    print(f"[TEST] store_case {case_dir} ...")
    t0 = time.time()
    h0 = u.store_case(case_dir)
    ent = u._case_entry(h0)
    print(f"[TEST] store_case 完成 {time.time() - t0:.1f}s "
          f"stages={len(ent.stages)}")
    n_stages = n_rounds * STAGES_PER_ROUND
    h = sub_handle(u, ent, n_stages) if n_rounds < ROUNDS else h0

    rng = np.random.default_rng(seed)
    x = gen_x(rng)
    print("[TEST] 填充 x ...")
    lo, img = x_image(x)
    u.h2c(img, lo, len(img))

    print(f"[TEST] 填充 W ({n_rounds} 轮) + 计算 golden ...")
    golden = np.zeros(n_rounds * OUT_PER_ROUND, dtype="<f4")
    xf = x.astype("<f4")
    # 10-27 探针定案: 逻辑 W 预置换到真实配对 (见文件头)
    from board_runners import _LMH_P_INV, _LMH_N_OUT
    t0 = time.time()
    for r in range(n_rounds):
        w_r = gen_w_round(rng)
        golden[r * 64:(r + 1) * 64] = xf @ w_r.astype("<f4")
        u.h2c(bytes(w_round_image(w_r[_LMH_P_INV, _LMH_N_OUT])),
              W_BASE + r * W_ROUND_STRIDE, W_ROUND_STRIDE)
        if (r + 1) % 50 == 0:
            print(f"[TEST]   W {r + 1}/{n_rounds} 轮 "
                  f"({time.time() - t0:.1f}s)")
    print(f"[TEST] W 填充+golden 完成 {time.time() - t0:.1f}s")

    print("[TEST] 投毒 out 区 ...")
    u.h2c(bytes([0xCC]) * align_up(n_rounds * OUT_ROUND_STRIDE),
          OUT_BASE, align_up(n_rounds * OUT_ROUND_STRIDE))

    print(f"[TEST] 发射 {n_stages} stages ...")
    t0 = time.time()
    counts = u.launch_case(h)
    print(f"[TEST] launch DONE {time.time() - t0:.1f}s beats0={counts[0]}")

    out, raw = read_out(u, n_rounds)
    np.save("/tmp/lmhead_got.npy", out)
    np.save("/tmp/lmhead_golden.npy", golden)
    np.save("/tmp/lmhead_out_raw.npy", np.frombuffer(raw, dtype=np.uint8))

    err = np.abs(out.astype("<f4") - golden)
    denom = np.maximum(np.abs(golden), 1.0)
    rel = err / denom
    atol, rtol = 0.05, 5e-3
    ok = (err <= atol) | (rel <= rtol)
    print(f"[TEST] max|err|={err.max():.6g} max rel={rel.max():.6g} "
          f"命中 {ok.sum()}/{ok.size}")
    if not ok.all():
        bad = int(np.argmax(~ok))
        print(f"[TEST] 首失配 n={bad}: got={out[bad]:.6g} "
              f"golden={golden[bad]:.6g}")
        print(f"[TEST] got  [0:8]={out[:8]}")
        print(f"[TEST] golden[0:8]={golden[:8]}")
    verdict = "PASS" if ok.all() else "FAIL"
    print(f"[TEST] {verdict} lm_head {n_rounds} 轮 "
          f"(tol: abs<={atol} 或 rel<={rtol})")
    return 0 if ok.all() else 1


def hex_lines_to_bytes(path, max_lines=None):
    """jabari runner 同口径: 每行 16B hex, fromhex 后反转 (byte15..byte0 序)."""
    out = bytearray()
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            out.extend(bytes.fromhex(s)[::-1])
            n += 1
            if max_lines is not None and n >= max_lines:
                break
    return bytes(out)


def load_w_jabari(u, path, n_rounds):
    """流式按轮解码 memory_init2.hex 并 h2c (整文件 540MB 文本, 不全读)."""
    t0 = time.time()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for r in range(n_rounds):
            buf = bytearray()
            while len(buf) < W_ROUND_STRIDE:
                raw = f.readline()
                if not raw:
                    raise RuntimeError(f"W hex 提前结束于轮 {r}")
                s = raw.strip()
                if not s or s.startswith("#"):
                    continue
                buf.extend(bytes.fromhex(s)[::-1])
            u.h2c(bytes(buf[:W_ROUND_STRIDE]),
                  W_BASE + r * W_ROUND_STRIDE, W_ROUND_STRIDE)
            if (r + 1) % 50 == 0:
                print(f"[TEST]   W {r + 1}/{n_rounds} 轮 "
                      f"({time.time() - t0:.1f}s)")
    print(f"[TEST] W 加载完成 {time.time() - t0:.1f}s")


def load_golden_jabari(case_dir, n_rounds):
    """case/smc_k/output_bank/bank7_final.hex: 每轮 2 行 = 该 SMC 32B(8 f32)."""
    golden = np.zeros(n_rounds * OUT_PER_ROUND, dtype="<f4")
    g3 = golden.reshape(n_rounds, NUM_SMC, 8)
    for k in range(NUM_SMC):
        p = os.path.join(case_dir, f"smc_{k}", "output_bank",
                         "bank7_final.hex")
        data = hex_lines_to_bytes(p, max_lines=n_rounds * 2)
        if len(data) < n_rounds * 32:
            raise RuntimeError(f"golden 行数不足: {p}")
        g3[:, k, :] = np.frombuffer(
            data[:n_rounds * 32], dtype="<f4").reshape(n_rounds, 8)
    return golden


def run_jabari(u, case_dir, iq_dir, n_rounds):
    """用 jabari 官方 memory_init 数据 + golden, 走我们自己 store/launch 链路."""
    print(f"[TEST] store_case {iq_dir} ...")
    t0 = time.time()
    h0 = u.store_case(iq_dir)
    ent = u._case_entry(h0)
    print(f"[TEST] store_case 完成 {time.time() - t0:.1f}s "
          f"stages={len(ent.stages)}")
    n_stages = n_rounds * STAGES_PER_ROUND
    h = sub_handle(u, ent, n_stages) if n_rounds < ROUNDS else h0

    hbm = os.path.join(case_dir, "hbm_data")
    print("[TEST] 加载 jabari x (memory_init1.hex) ...")
    t0 = time.time()
    x = hex_lines_to_bytes(os.path.join(hbm, "memory_init1.hex"))
    u.h2c(x, X_BASE, len(x))
    print(f"[TEST] x {len(x)}B 完成 {time.time() - t0:.1f}s")

    print(f"[TEST] 加载 jabari W (memory_init2.hex, {n_rounds} 轮) ...")
    load_w_jabari(u, os.path.join(hbm, "memory_init2.hex"), n_rounds)

    print("[TEST] 加载 golden (bank7_final.hex x8) ...")
    golden = load_golden_jabari(case_dir, n_rounds)

    print("[TEST] 投毒 out 区 ...")
    u.h2c(bytes([0xCC]) * align_up(n_rounds * OUT_ROUND_STRIDE),
          OUT_BASE, align_up(n_rounds * OUT_ROUND_STRIDE))

    print(f"[TEST] 发射 {n_stages} stages ...")
    t0 = time.time()
    counts = u.launch_case(h)
    print(f"[TEST] launch DONE {time.time() - t0:.1f}s beats0={counts[0]}")

    out, raw = read_out(u, n_rounds)
    np.save("/tmp/lmhead_jabari_got.npy", out)
    np.save("/tmp/lmhead_jabari_golden.npy", golden)
    np.save("/tmp/lmhead_jabari_out_raw.npy", np.frombuffer(raw, np.uint8))

    # 与 jabari runner 同容差口径:
    # |a-g| <= atol + rtol*max(|a|,|g|); NaN==NaN, Inf 须同号, 0==0
    rtol = float(os.environ.get("MM_VERIFY_RTOL", "1e-3"))
    atol = float(os.environ.get("MM_VERIFY_ATOL", "1e-2"))
    a = out.astype("<f4")
    g = golden
    err = np.abs(a - g)
    base = np.maximum(np.abs(a), np.abs(g))
    ok = ((a == g)
          | (np.isnan(a) & np.isnan(g))
          | (err <= atol + rtol * base))
    exact = out.view("<u4") == g.view("<u4")
    rel = err / np.maximum(base, 1e-30)
    print(f"[TEST] 位精确 {exact.sum()}/{exact.size} "
          f"({exact.mean() * 100:.1f}%)  max|err|={err.max():.6g} "
          f"max rel={rel.max():.6g} 容差命中 {ok.sum()}/{ok.size}")
    if not ok.all():
        bad = int(np.argmax(~ok))
        print(f"[TEST] 首失配 n={bad} (轮 {bad // 64}, smc {(bad % 64) // 8}, "
              f"lane {bad % 8}): got={a[bad]:.6g} golden={g[bad]:.6g}")
        print(f"[TEST] got  [0:8]={a[:8]}")
        print(f"[TEST] golden[0:8]={g[:8]}")
    verdict = "PASS" if ok.all() else "FAIL"
    print(f"[TEST] {verdict} lm_head jabari-data {n_rounds} 轮 "
          f"(rtol={rtol} atol={atol})")
    return 0 if ok.all() else 1


def run_probe_map(u, case_dir):
    """单轮映射探针: x=全1, W 每 SMC-tile 内 ramp -> 检验 (k,n)->stream 映射."""
    h0 = u.store_case(case_dir)
    ent = u._case_entry(h0)
    h = sub_handle(u, ent, STAGES_PER_ROUND)
    x = np.ones(K_DIM, dtype="<f2")
    lo, img = x_image(x)
    u.h2c(img, lo, len(img))
    w_r = np.zeros((K_DIM, OUT_PER_ROUND), dtype="<f2")
    for t in range(KTILES):
        for k in range(NUM_SMC):
            # k-major 假设下位置 (kl,nl) 填 kl (每 tile 内相同图案)
            w_r[t * 256:(t + 1) * 256, k * 8:(k + 1) * 8] = \
                np.arange(256, dtype="<f2")[:, None]
    u.h2c(bytes(w_round_image(w_r)), W_BASE, W_ROUND_STRIDE)
    u.h2c(bytes([0xCC]) * DMA_ALIGN, OUT_BASE, DMA_ALIGN)
    u.launch_case(h)
    out, _ = read_out(u, 1)
    print(f"[PROBE] x=1, W[kl][nl]=kl (k-major 填充假设):")
    print(f"[PROBE] out[0:8]  = {out[:8]}")
    print(f"[PROBE] out[56:64]= {out[56:64]}")
    exp = 4096 * 255 / 2  # 若 x/W 映射都正确, 每列和 = sum(kl)=32640 * 16 tiles
    print(f"[PROBE] 若映射正确每元素应 = 16*sum(0..255) = {16 * 255 * 256 // 2}"
          f" (exp per col {exp * 16:.0f})")
    np.save("/tmp/lmhead_probe_map.npy", out)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--probe", choices=["map"])
    ap.add_argument("--jabari", metavar="CASE_DIR",
                    help="用 jabari 官方 case 数据/golden (不自造数据)")
    ap.add_argument("--seed", type=int, default=20261024)
    ap.add_argument("--timeout-s", type=float, default=10.0)
    args = ap.parse_args()

    backend = os.environ.get("U280_BACKEND", "xdma")
    with U280(backend=backend, timeout_s=args.timeout_s) as u:
        u.reset_smi()
        if args.probe == "map":
            return run_probe_map(u, args.case_dir)
        if args.jabari:
            return run_jabari(u, args.jabari, args.case_dir, args.rounds)
        return run_verify(u, args.case_dir, args.rounds, args.seed)


if __name__ == "__main__":
    sys.exit(main())
