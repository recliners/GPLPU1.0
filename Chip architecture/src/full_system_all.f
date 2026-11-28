// AIACC design-only source list.
// Paths are relative to this file's directory.
// Nested lists use -F so their entries resolve relative to each .f file.

// 1. SMI infrastructure
-F SMI/smi_rtl.f

// 2. DesignWare AXI golden slave (SMI LSU backends)
-F DW_axi_gs/DW_axi_gs.f

// 3. DesignWare AXI golden master (STB backends)
-F DW_axi_gm/DW_axi_gm.f

// 4. SMC modules, ds/stb/ldb bridges and SMC array integration
-F SMC/smc_rtl_f.f

// 5. NoC
-F data_engine/data_engine.f

// 6. Synthesizable integration top
aiacc_top_f.v
