#include <cstdlib>
#include <iostream>
#include <string>

#include "lnorm_rsqrt_bcast_lsu_op.h"

int main(int argc, char* argv[]) {
    std::string case_root =
        "/home/jabari/aiacc_rtl_4.21/test_atomic_ops/multi_inst_stage/"
        "lnorm_rsqrt_bcast_lcs";
    std::string hbm_dir =
        "/home/jabari/aiacc_rtl_4.21/data_engine/sram";
    uint32_t seed = 12345;
    if (argc > 1) case_root = argv[1];
    if (argc > 2) hbm_dir = argv[2];
    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    uint32_t tiles = 64;
    if (const char* value = std::getenv("LNORM_BCAST_TILES_PER_SIM"))
        tiles = static_cast<uint32_t>(std::stoul(value));

    aiacc::lsu::LnormRsqrtBcastLsuOp op;
    op.set_compute_desc(
        aiacc::lsu::LnormRsqrtBcastLsuOp::default_compute_desc());
    aiacc::lsu::LsuCaseConfig config;
    config.case_name = "lnorm_rsqrt_bcast_lcs";
    config.case_root = case_root;
    config.hbm_init_dir = hbm_dir;
    config.seed_base = seed;
    op.set_case_config(config);

    if (!op.assemble_full_case_multitile(tiles)) {
        std::cerr << "ERROR: assemble failed\n";
        return 1;
    }
    std::cout << "SUCCESS: lnorm_rsqrt bcast case generated at "
              << case_root << '\n';
    return 0;
}
