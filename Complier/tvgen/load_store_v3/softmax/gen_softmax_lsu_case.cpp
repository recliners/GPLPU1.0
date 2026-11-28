#include <cstdlib>
#include <iostream>
#include <string>
#include "softmax_lsu_op.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <case_root> <hbm_dir> [seed]\n";
        return 2;
    }
    std::string case_root = argv[1];
    std::string hbm_dir = argv[2];
    uint32_t seed = 20260712;   // 与 sigmoid LSU 权威跑次种子对齐

    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    // 片上路径：SOFTMAX_HOST_MAX / SOFTMAX_HOST_SUM 默认未设 = 全片上归约（不设 env）。
    aiacc::lsu::SoftmaxLsuOp op;
    op.set_compute_desc(aiacc::lsu::SoftmaxLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "softmax_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    if (!op.assemble_softmax_case()) {
        std::cerr << "ERROR: assemble_softmax_case failed\n";
        return 1;
    }

    std::cout << "SUCCESS: softmax L-C-S case generated at "
              << case_root << " (seed=" << seed << ")\n";
    return 0;
}
