#include <cstdlib>
#include <iostream>
#include <string>

#include "cat_lsu_op.h"

int main(int argc, char* argv[]) {
    // Defaults point at RTL *copy* tree (never write into original aiacc_rtl_4.21 cases
    // unless caller overrides).
    std::string case_root =
        "/home/jabari/IPSet/1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim/multi_inst_stage/cat_ls_full";
    std::string hbm_dir = "/home/jabari/IPSet/1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim/multi_inst_stage/cat_ls_full/hbm_init";
    uint32_t seed = 20260715;

    if (argc > 1) case_root = argv[1];
    if (argc > 2) hbm_dir = argv[2];
    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));

    const uint32_t M = [&]() {
        const char* v = std::getenv("CAT_TILES_PER_SIM");
        return (v && *v) ? static_cast<uint32_t>(std::strtoul(v, nullptr, 0)) : 1u;
    }();

    aiacc::lsu::CatLsuOp op;
    op.set_compute_desc(aiacc::lsu::CatLsuOp::default_compute_desc());

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "cat_ls_full";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    bool ok = false;
    if (M <= 1) {
        ok = op.assemble_full_case_multistage();
    } else {
        // 大块 resident: [A×M | B×M | Y×M]
        ok = op.assemble_full_case_resident_ls(M);
    }
    if (!ok) {
        std::cerr << "ERROR: assemble failed (M=" << M << ")\n";
        return 1;
    }

    std::cout << "SUCCESS: cat L-S"
              << (M <= 1 ? " single-tile" : " resident multitile") << " at " << case_root
              << "\n  A/B=128w Y=256w  M=" << M
              << "  layout=" << (M <= 1 ? "single" : "[A×M|B×M|Y×M]")
              << "  CAT_DUMP_DIR="
              << (std::getenv("CAT_DUMP_DIR") ? std::getenv("CAT_DUMP_DIR") : "(rng)")
              << "  CAT_BASE_TILE="
              << (std::getenv("CAT_BASE_TILE") ? std::getenv("CAT_BASE_TILE") : "0")
              << "  CAT_TOTAL_TILES="
              << (std::getenv("CAT_TOTAL_TILES") ? std::getenv("CAT_TOTAL_TILES") : "?")
              << "\n";
    return 0;
}
