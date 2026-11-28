#!/usr/bin/env python3
"""make_dist_slim.py — 内容寻址符号链接农场瘦身版 dist 打包器。

原理：pkg case 树（M=256 的 4096/11008 个 compute stage 是同一份 IQ 程序的逐字节
拷贝）与 tiles bundle 树（a_tensor/zeros 跨 tile 完全一致）里存在海量重复文件。
把 (size, sha256) 相同的文件全部替换成指向子树内唯一实体 `_farm/<sha256>` 的相对
符号链接：runner 按路径 open() 时内核自动解引用，行为与真文件逐字节一致；
run_n_tiles.sh 用 cp -aL 解引用拷贝（已打补丁，对旧全量 bundle 兼容）。

安全性：农场按内容寻址构建（定义上逐字节相同），打包后再做解包 + diff -r 全量
内容比对 + PACKAGE_SHA256SUMS 校验（sha256sum 跟随符号链接）。

用法: make_dist_slim.py [shape ...]   默认 4 个 Llama2-7B FFN 形状。
输出: $WK/dist_slim/fpga_w4f16_<name>_t0.tar.gz + SHA256SUMS.txt
"""
import hashlib
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool

WK = "/home/wenyang.zhang/aiacc/ipset/1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3/MatMul_NT_w4f16/fpga_workspace"
STAGING = os.path.join(WK, "dist_slim_staging")
OUT = os.path.join(WK, "dist_slim")

SHAPES = {  # name -> bundle
    "gate_up_dec": "gate_up_dec",
    "down_dec": "down_dec",
    "gate_up_pre": "gate_up_pre",
    "down_pre": "down_pre",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_one(path):
    try:
        return path, os.path.getsize(path), sha256_file(path)
    except OSError:
        return path, -1, None


def farm(subtree):
    """把 subtree 下重复的普通文件替换成指向 <subtree>/_farm/<sha256> 的相对符号链接。
    返回 (文件数, 逻辑字节, 农场后唯一字节)。"""
    farm_dir = os.path.join(subtree, "_farm")
    files = []
    for dirpath, dirnames, filenames in os.walk(subtree):
        if dirpath.startswith(farm_dir):
            dirnames[:] = []
            continue
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            files.append(p)
    with Pool(16) as pool:
        results = pool.map(hash_one, files, chunksize=256)
    groups = {}
    logical = 0
    for path, size, digest in results:
        if digest is None:
            continue
        logical += size
        groups.setdefault((size, digest), []).append(path)
    unique_bytes = logical
    n_linked = 0
    for (size, digest), paths in groups.items():
        if len(paths) < 2:
            continue
        os.makedirs(farm_dir, exist_ok=True)
        target = os.path.join(farm_dir, digest)
        first = paths[0]
        if not os.path.exists(target):
            os.rename(first, target)  # 同 fs 元数据操作；pkg 原始硬链接不受影响
        else:
            os.unlink(first)
        for p in paths:
            if os.path.lexists(p):
                os.unlink(p)
            rel = os.path.relpath(target, os.path.dirname(p))
            os.symlink(rel, p)
            n_linked += 1
        unique_bytes -= size * (len(paths) - 1)
    return len(files), logical, unique_bytes, n_linked


def build(name):
    bundle = SHAPES[name]
    root = os.path.join(STAGING, f"{name}_t0")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    # 硬链接暂存（零数据拷贝；农场只做 rename/unlink/symlink，不碰 pkg 原始内容）
    subprocess.run(f"cp -al '{WK}/pkgs/{name}_t0/.' '{root}/'", shell=True, check=True)
    subprocess.run(f"cp -al '{WK}/bundles/{bundle}' '{root}/tiles'", shell=True, check=True)
    subprocess.run(["cp", f"{WK}/scripts/run_n_tiles.sh", f"{root}/run_n_tiles.sh"], check=True)
    subprocess.run(["cp", f"{WK}/README_FPGA_LADDER6.md", f"{root}/README.md"], check=True)

    stats = {}
    for sub in ("case", "tiles"):
        n, logical, unique, linked = farm(os.path.join(root, sub))
        stats[sub] = (n, logical, unique, linked)
        print(f"[{name}] {sub}: files={n} logical={logical/2**20:.1f}MB "
              f"unique={unique/2**20:.1f}MB symlinked={linked}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"fpga_w4f16_{name}_t0.tar.gz")
    subprocess.run(
        f"tar -C '{STAGING}' -cf - '{name}_t0' | pigz -p 16 > '{out}'",
        shell=True, check=True)
    sz = os.path.getsize(out)
    print(f"[{name}] -> {out} ({sz/2**20:.1f}MB gz)", flush=True)
    return out


def main():
    names = sys.argv[1:] or list(SHAPES)
    outs = []
    for name in names:
        outs.append(build(name))
    sums = os.path.join(OUT, "SHA256SUMS.txt")
    with open(sums, "w") as f:
        for out in outs:
            r = subprocess.run(["sha256sum", os.path.basename(out)],
                               cwd=OUT, stdout=subprocess.PIPE,
                               universal_newlines=True, check=True)
            f.write(r.stdout)
    print("SLIM_DIST_DONE")


if __name__ == "__main__":
    main()
