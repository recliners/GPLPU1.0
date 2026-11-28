#include <cstdlib>
#include <iostream>
#include <string>
#include "lnorm_rsqrt_lsu_op.h"

// 用法: gen_lnorm_rsqrt_lsu_case <case_root> <hbm_dir> [seed]
// 环境变量:
//   LNORM_SELF_BIN / LNORM_OTHER_BIN  真实 llama trace(fp32)
//   LNORM_BASE_TILE                   本次仿真起始 global tile(默认 0)
//   LNORM_TILES_PER_SIM               一次仿真 tile 数 K(默认 80)
int main(int argc, char* argv[]) {
    std::string case_root = "/home/jabari/aiacc_4.21/JianYuan/test_atomic_ops/multi_inst_stage/lnorm_rsqrt_lcs";
    std::string hbm_dir   = "/home/jabari/aiacc_4.21/JianYuan/data_engine/sram";
    uint32_t seed = 12345;

    if (argc > 1) case_root = argv[1];
    if (argc > 2) hbm_dir = argv[2];
    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    uint32_t K = 80;
    if (const char* e = std::getenv("LNORM_TILES_PER_SIM")) K = static_cast<uint32_t>(std::stoul(e));

    aiacc::lsu::LnormRsqrtLsuOp op;
    op.set_compute_desc(aiacc::lsu::LnormRsqrtLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "lnorm_rsqrt_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    if (!op.assemble_full_case_multitile(K)) {
        std::cerr << "ERROR: assemble failed (K=" << K << ")" << std::endl;
        return 1;
    }

    std::cout << "SUCCESS: lnorm_rsqrt case generated at " << case_root << std::endl;
    return 0;
}
