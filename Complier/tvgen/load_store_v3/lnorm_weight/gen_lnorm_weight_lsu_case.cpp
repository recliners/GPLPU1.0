#include <cstdlib>
#include <iostream>
#include <string>
#include "lnorm_weight_lsu_op.h"

// 用法: gen_lnorm_weight_lsu_case <case_root> <hbm_dir> [seed]
// 环境变量:
//   LNW_SELF_BIN / LNW_OTHER_BIN  真实 llama trace(fp16;other=weight[4096])
//   LNW_BASE_TILE                 本次仿真起始 global tile(默认 0;须为偶,配合 M 偶)
//   LNW_M                         每片 DDR/每 SMC 的 tile 数(默认 126,须为偶)
int main(int argc, char* argv[]) {
    std::string case_root = "/home/jabari/aiacc_rtl_4.21/test_atomic_ops/multi_inst_stage/lnorm_weight_lcs";
    std::string hbm_dir   = "/home/jabari/aiacc_rtl_4.21/data_engine/sram";
    uint32_t seed = 12345;

    if (argc > 1) case_root = argv[1];
    if (argc > 2) hbm_dir = argv[2];
    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    uint32_t M = 126;
    if (const char* e = std::getenv("LNW_M")) M = static_cast<uint32_t>(std::stoul(e));
    if (M % 2 != 0) { std::cerr << "ERROR: M 必须为偶数(col_seg 跨 SMC 对齐)\n"; return 1; }

    aiacc::lsu::LnormWeightLsuOp op;
    op.set_compute_desc(aiacc::lsu::LnormWeightLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "lnorm_weight_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    if (!op.assemble_full_case_resident(M,
            aiacc::lsu::LnormWeightLsuOp::OTHER_CYCLE,
            aiacc::lsu::LnormWeightLsuOp::OTHER_REGION_WORDS)) {
        std::cerr << "ERROR: assemble_full_case_resident failed (M=" << M << ")" << std::endl;
        return 1;
    }

    std::cout << "SUCCESS: lnorm_weight case generated at " << case_root << std::endl;
    return 0;
}
