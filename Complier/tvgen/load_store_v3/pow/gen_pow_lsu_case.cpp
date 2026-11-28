#include <iostream>
#include <string>
#include "pow_lsu_op.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <case_root> <hbm_dir> [seed]\n";
        return 2;
    }
    std::string case_root = argv[1];
    std::string hbm_dir = argv[2];
    uint32_t seed = 20260710;

    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    aiacc::lsu::PowLsuOp op;
    op.set_compute_desc(aiacc::lsu::PowLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "pow_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    if (!op.assemble_full_case_multistage()) {
        std::cerr << "ERROR: assemble_full_case_multistage failed\n";
        return 1;
    }

    std::cout << "SUCCESS: random pow L-C-S case generated at "
              << case_root << " (seed=" << seed << ")\n";
    return 0;
}
