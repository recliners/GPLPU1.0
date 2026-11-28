#include <cstdlib>
#include <iostream>
#include <string>
#include "sig_lsu_op.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <case_root> <hbm_dir> [seed]\n";
        return 2;
    }
    std::string case_root = argv[1];
    std::string hbm_dir = argv[2];
    uint32_t seed = 20260719;   // 与原工作区 sigmoid LSU 权威跑次种子对齐

    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    // Sigmoid Phase0 (片上 FPtoFP upcast) 由 SIGMOID_ONCHIP_UPCAST=1 触发；
    // 不设时 sigmoid_op 走 host 预写 -x 的兼容路径，Phase0 不生成。
    // LSU 流程需要片上路径，故在 compile 前 setenv。
    ::setenv("SIGMOID_ONCHIP_UPCAST", "1", /*overwrite=*/1);

    aiacc::lsu::SigLsuOp op;
    op.set_compute_desc(aiacc::lsu::SigLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "sigmoid_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    if (!op.assemble_full_case_multistage()) {
        std::cerr << "ERROR: assemble_full_case_multistage failed\n";
        return 1;
    }

    std::cout << "SUCCESS: sigmoid L-C-S case generated at "
              << case_root << " (seed=" << seed << ")\n";
    return 0;
}
