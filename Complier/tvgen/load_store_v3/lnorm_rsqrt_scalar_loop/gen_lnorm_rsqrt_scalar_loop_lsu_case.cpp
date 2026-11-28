#include <cstdlib>
#include <iostream>
#include <string>

#include "lnorm_rsqrt_scalar_loop_lsu_op.h"

// 布局: assemble_full_case_resident — [all input | all other(2w/tile) | all output]
int main(int argc, char* argv[]) {
    std::string case_root =
        "/home/jabari/aiacc_rtl_4.21/test_atomic_ops/multi_inst_stage/"
        "lnorm_rsqrt_scalar_loop_lcs";
    std::string hbm_dir =
        "/home/jabari/aiacc_rtl_4.21/data_engine/sram";
    uint32_t seed = 12345;
    if (argc > 1) case_root = argv[1];
    if (argc > 2) hbm_dir = argv[2];
    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    uint32_t M = 64;
    if (const char* value = std::getenv("LNORM_BCAST_TILES_PER_SIM"))
        M = static_cast<uint32_t>(std::stoul(value));

    aiacc::lsu::LnormRsqrtScalarLoopLsuOp op;
    op.set_compute_desc(
        aiacc::lsu::LnormRsqrtScalarLoopLsuOp::default_compute_desc());
    aiacc::lsu::LsuCaseConfig config;
    config.case_name = "lnorm_rsqrt_scalar_loop_lcs";
    config.case_root = case_root;
    config.hbm_init_dir = hbm_dir;
    config.seed_base = seed;
    op.set_case_config(config);

    const uint32_t other_cycle = M;
    const uint32_t other_region_words =
        M * static_cast<uint32_t>(aiacc::lsu::LnormRsqrtScalarLoopLsuOp::OTHER_WORDS);

    if (!op.assemble_full_case_resident(M, other_cycle, other_region_words)) {
        std::cerr << "ERROR: assemble_full_case_resident failed\n";
        return 1;
    }
    std::cout << "SUCCESS: scalar-loop lnorm_rsqrt resident case generated at "
              << case_root << " (M=" << M
              << ", other_region=" << other_region_words << "w)\n";
    return 0;
}
