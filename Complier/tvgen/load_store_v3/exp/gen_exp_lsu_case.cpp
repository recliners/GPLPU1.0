#include <cstdlib>
#include <iostream>
#include <string>
#include "exp_lsu_op.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <case_root> <hbm_dir> [seed]\n";
        return 2;
    }
    std::string case_root = argv[1];
    std::string hbm_dir = argv[2];
    uint32_t seed = 20260712;

    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    aiacc::lsu::ExpLsuOp op;
    op.set_compute_desc(aiacc::lsu::ExpLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "exp_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    // dense（EXP_DENSE=1，需求形状 1×1×11008 fp16）：5-stage upcast/exp/downcast 组装。
    const char* d = std::getenv("EXP_DENSE");
    if (d && d[0] == '1' && d[1] == '\0') {
        if (!op.assemble_exp_dense_case()) {
            std::cerr << "ERROR: assemble_exp_dense_case failed\n";
            return 1;
        }
        std::cout << "SUCCESS: dense exp case generated at " << case_root
                  << " (seed=" << seed << ")\n";
        return 0;
    }

    if (!op.assemble_full_case_multistage()) {
        std::cerr << "ERROR: assemble_full_case_multistage failed\n";
        return 1;
    }

    std::cout << "SUCCESS: random exp L-C-S case generated at "
              << case_root << " (seed=" << seed << ")\n";
    return 0;
}
