#include <cstdlib>
#include <iostream>
#include <string>
#include "rotary_lsu_op.h"

// 用法: gen_rotary_lsu_case <case_root> <hbm_dir> [seed]
// 环境变量:
//   ROT_SELF_BIN / ROT_OTHER_BIN  真实 llama rotary trace(fp16)
//   ROT_BASE_TILE                 本次仿真起始 global tile(默认 0)
//   ROT_TILES_PER_SIM             一次仿真每 SMC tile 数 M(默认 64)
// 布局: assemble_full_case_resident — [all input | all other | all output]
int main(int argc, char* argv[]) {
    std::string case_root = "/home/jabari/aiacc_4.21/JianYuan/test_atomic_ops/multi_inst_stage/rotary_lcs";
    std::string hbm_dir   = "/home/jabari/aiacc_4.21/JianYuan/data_engine/sram";
    uint32_t seed = 12345;

    if (argc > 1) case_root = argv[1];
    if (argc > 2) hbm_dir = argv[2];
    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    uint32_t M = 64;
    if (const char* e = std::getenv("ROT_TILES_PER_SIM")) M = static_cast<uint32_t>(std::stoul(e));

    aiacc::lsu::RotaryLsuOp op;
    op.set_compute_desc(aiacc::lsu::RotaryLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "rotary_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    // 每 tile 一份 other(8w),连续紧排: other_cycle=M, other_region=M*8
    const uint32_t other_cycle = M;
    const uint32_t other_region_words =
        M * static_cast<uint32_t>(aiacc::lsu::RotaryLsuOp::OTHER_WORDS);

    if (!op.assemble_full_case_resident(M, other_cycle, other_region_words)) {
        std::cerr << "ERROR: assemble_full_case_resident failed (M=" << M << ")" << std::endl;
        return 1;
    }

    std::cout << "SUCCESS: rotary resident case generated at " << case_root
              << " (M=" << M << ", other_region=" << other_region_words << "w)" << std::endl;
    return 0;
}
