#include <cstdlib>
#include <iostream>
#include <string>
#include "silu_lsu_op.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <case_root> <hbm_dir> [seed]\n";
        return 2;
    }
    std::string case_root = argv[1];
    std::string hbm_dir = argv[2];
    uint32_t seed = 20260916;   // silu 首次 LSU 全链路默认种子

    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    // 与 gen_sigmoid 不同：SiluOp::compile_two_stage 无条件生成三相
    // （Phase0 直接调 SigmoidOp::compile_upcast 静态方法，不读
    //   SIGMOID_ONCHIP_UPCAST env），这里无需 setenv。

    aiacc::lsu::SiluLsuOp op;
    op.set_compute_desc(aiacc::lsu::SiluLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "silu_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    // SILU_DENSE=1：需求形状（8×fp16/word 连续直通）6-stage 组装；
    // 默认路径保持原三相合并 multistage，行为位级不变。
    const char* dense_env = std::getenv("SILU_DENSE");
    const bool dense = (dense_env && dense_env[0] == '1' && dense_env[1] == '\0');
    const bool ok = dense ? op.assemble_silu_dense_case()
                          : op.assemble_full_case_multistage();
    if (!ok) {
        std::cerr << "ERROR: assemble failed (dense=" << dense << ")\n";
        return 1;
    }

    std::cout << "SUCCESS: silu L-C-S case generated at "
              << case_root << " (seed=" << seed << ")\n";
    return 0;
}
