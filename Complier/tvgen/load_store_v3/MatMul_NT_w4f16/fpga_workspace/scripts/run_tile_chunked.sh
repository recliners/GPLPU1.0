#!/usr/bin/env bash
# run_tile_chunked.sh — 超长 stage 序列的 tile 分段跑法（绕开单次运行时长限制）。
#
# 原理：runner 原生支持 --stage-range A-B；多段之间用 --no-soft-reset 保持 UR/SMC
# 状态延续（w4f16 的 UR 不耐复位，绝不能加 --soft-reset-every）。每段仍会重载 HBM
# 输入（幂等写同值，不影响 store 区与 UR，属冗余但安全）。
#
# 段0        : 完整流程（soft reset + HBM 载图 + stages 0..C-1）
# 段1..n-2   : --no-soft-reset --stage-range；该段结束必然比对 FAIL（输出尚未 store），
#              属预期，成功判据 = 日志尾部出现比对结论行（说明该段 stage 全部下发完毕）
# 段n-1      : --no-soft-reset --stage-range；正常比对，CASE PASS 判据
#
# 用法: ./run_tile_chunked.sh <tile_idx> [chunk_size] [dumps_dir]
#   dumps_dir 给了的话，最后一段加 --dump-ordered 落逻辑输出（链式 producer 采集用）
set -uo pipefail
PKG=$(cd "$(dirname "$0")" && pwd)
T=${1:?usage: run_tile_chunked.sh <tile_idx> [chunk_size] [dumps_dir]}
CHUNK=${2:-2000}
DUMPS=${3:-}
TB=$(printf "%s/tiles/tile_%04d" "$PKG" "$T")
if [[ ! -f "$TB/segments/segments.json" ]]; then
  echo "missing bundle: $TB" >&2; exit 1
fi
rm -rf "$PKG/case/hbm_data"
cp -aL "$TB/segments" "$PKG/case/hbm_data"
for s in "$PKG"/case/smc_*; do rm -rf "$s/output_bank"; done
cp -a "$TB/golden/." "$PKG/case/"
cp "$TB/meta_v3.json" "$PKG/case/meta_v3.json"

NSTAGE=$(ls -d "$PKG/case/smi_iq_inst"/stage_* | wc -l)
TT=$(printf %04d "$T")
echo "tile $T: $NSTAGE stages, chunk=$CHUNK"
pass=true
for ((lo=0; lo<NSTAGE; lo+=CHUNK)); do
  hi=$((lo+CHUNK-1)); ((hi>=NSTAGE)) && hi=$((NSTAGE-1))
  last=0; ((hi==NSTAGE-1)) && last=1
  log="$PKG/logs_tile_${TT}_chunk_$(printf %05d-%05d "$lo" "$hi").txt"
  args=(--stage-range "$lo-$hi")
  ((lo>0)) && args+=(--no-soft-reset)
  if ((last)) && [[ -n "$DUMPS" ]]; then
    mkdir -p "$DUMPS"
    args+=(--dump-ordered "$DUMPS/tile_${TT}.bin")
  fi
  echo "===== tile $T chunk stages $lo-$hi ($((hi-lo+1))/$NSTAGE) begin $(date +%H:%M:%S) ====="
  "$PKG/run_one_case.sh" "${args[@]}" > "$log" 2>&1
  rc=$?
  if ((last)); then
    if ((rc!=0)); then echo "[tile $T] chunk $lo-$hi FAIL (log: $log)"; pass=false; break; fi
    echo "[tile $T] chunk $lo-$hi PASS"
  else
    # 中间段：退出码必非 0（比对失败），判据 = 日志尾部有比对结论行
    if tail -20 "$log" | grep -qE "DDR bit-exact|\[ERR\] smc_.* FAIL"; then
      echo "[tile $T] chunk $lo-$hi stages done (compare fail 属预期)"
    else
      echo "[tile $T] chunk $lo-$hi 疑似中断：日志尾部无比对结论（log: $log）"
      tail -5 "$log"
      pass=false; break
    fi
  fi
done
if $pass; then echo "TILE $T CHUNKED PASS"; else echo "TILE $T CHUNKED FAIL"; exit 1; fi
