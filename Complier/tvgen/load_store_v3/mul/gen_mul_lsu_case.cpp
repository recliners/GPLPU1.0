#include <iostream>
#include <string>
#include "mul_lsu_op.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <case_root> <hbm_dir> [seed]\n"
                  << "  MUL_CASE=1..8      FP16 多形状模式(resident 多 tile 流程)\n"
                  << "  MUL_TILES_PER_SIM  每 SMC tile 数覆盖(默认按形状取)\n"
                  << "  MUL_BASE_TILE      分片起始全局 tile(大形状多片续跑)\n"
                  << "  不设 MUL_CASE      经典 multistage 回归(行为与原版一致)\n";
        return 2;
    }
    std::string case_root = argv[1];
    std::string hbm_dir = argv[2];
    uint32_t seed = 20260710;

    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    aiacc::lsu::MulCaseSpec spec;
    std::string spec_err;
    if (!aiacc::lsu::MulCaseSpec::from_env(spec, spec_err)) {
        std::cerr << "ERROR: " << spec_err << "\n";
        return 1;
    }

    aiacc::lsu::MulLsuOp op;

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;

    if (spec.case_id == 0) {
        // ---- 经典 multistage 回归路径(未设 MUL_CASE, 与原版逐字节一致) ----
        op.set_compute_desc(aiacc::lsu::MulLsuOp::default_compute_desc());
        cfg.case_name = "mul_lcs";
        op.set_case_config(cfg);

        if (!op.assemble_full_case_multistage()) {
            std::cerr << "ERROR: assemble_full_case_multistage failed\n";
            return 1;
        }

        std::cout << "SUCCESS: random mul L-C-S case generated at "
                  << case_root << " (seed=" << seed << ")\n";
        return 0;
    }

    // ---- MUL_CASE=1..7: FP16 resident 多 tile 流程 ----
    op.set_case_spec(spec);
    op.set_compute_desc(aiacc::lsu::MulLsuOp::case_compute_desc(spec));
    cfg.case_name = "mul_case" + std::to_string(spec.case_id) + "_lcs";
    op.set_case_config(cfg);

    if (!op.assemble_full_case_resident(spec.tiles_per_sim, spec.other_cycle,
                                        spec.other_region_words())) {   // 256W 对齐
        std::cerr << "ERROR: assemble_full_case_resident failed\n";
        return 1;
    }
    if (!op.write_case_artifacts(case_root, seed, 1)) {
        std::cerr << "ERROR: write_case_artifacts failed\n";
        return 1;
    }

    std::cout << "SUCCESS: mul_case" << static_cast<uint32_t>(spec.case_id)
              << " resident case generated at " << case_root
              << " (seed=" << seed << ", M=" << spec.tiles_per_sim
              << ", base_tile=" << spec.base_tile << ")\n";
    return 0;
}
