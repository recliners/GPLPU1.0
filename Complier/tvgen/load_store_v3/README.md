# load_store_v3

Load → Compute → Store 多阶段测试生成器。

本目录属于独立工具区 `3_tool/tvgen`，不是 smtools 本地 hook。测试入口：

```bash
cd <wksp>
2_verification/aiacc/testbench/scripts/run_lcs_test.sh mul --seed 20260712
```

运行时行为：

1. 在 `3_tool/tvgen/out/` 编译生成器；
2. 在 `verification/testbench/sim/multi_inst_stage/<op>_lcs/` 生成输入和 golden；
3. 使用 `smsim -s aiacc_ms` 编译并运行 RTL；
4. 在 case 的 `results.aiacc_ms.typ/` 保存日志和状态；
5. 在 `results.aiacc_ms.typ/waves/` 保存 FSDB；
6. 执行 UR、DDR 和 numpy 三方比对。

生成器必须显式接收 `<case_root> <hbm_dir> [seed]`，不得依赖旧 RTL 仓库的绝对路径。
