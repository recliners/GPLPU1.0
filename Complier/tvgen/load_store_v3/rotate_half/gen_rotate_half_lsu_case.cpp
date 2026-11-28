#include <cstdlib>
#include <iostream>
#include <string>

#include "rotate_half_lsu_op.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0]
                  << " <case_root> <hbm_dir> [seed] [words]\n";
        return 2;
    }
    std::string case_root = argv[1];
    std::string hbm_dir = argv[2];
    uint32_t seed = 12345;
    uint16_t words = aiacc::lsu::RotateHalfLsuOp::WORDS_PER_TILE;

    if (argc > 3) seed = static_cast<uint32_t>(std::stoul(argv[3]));
    if (argc > 4) words = static_cast<uint16_t>(std::stoul(argv[4]));

    if (words == 0 || words > aiacc::lsu::RotateHalfLsuOp::WORDS_PER_TILE ||
        (words % aiacc::lsu::RotateHalfLsuOp::ROW_WORDS) != 0) {
        std::cerr << "ERROR: words must be a positive multiple of 16 and <= 256\n";
        return 2;
    }

    aiacc::lsu::RotateHalfLsuOp op;
    op.set_compute_desc(aiacc::lsu::RotateHalfLsuOp::default_compute_desc(words));

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "rotate_half_lsu_v3_test";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;
    op.set_case_config(cfg);

    // 多 tile：RH_TILES=M（>1）走 resident 布局组装；
    // 例：Prefill 8192 rows → RH_TILES=512；Decode 32 rows → RH_TILES=2。
    // TB 限制（HBM 模型 65536 行 + MAX_MULTI_STAGES=512）下 Prefill 需分批：
    //   每批 RH_TILES<=170（output 原地写回 input 区），用 RH_BASE_TILE 定全局起点，
    //   如 512 = 170+170+170+2 四批：RH_BASE_TILE=0/170/340/510。
    uint32_t tiles = 1;
    uint32_t base_tile = 0;
    if (const char* e = std::getenv("RH_TILES")) {
        tiles = static_cast<uint32_t>(std::stoul(e));
    }
    if (const char* e = std::getenv("RH_BASE_TILE")) {
        base_tile = static_cast<uint32_t>(std::stoul(e));
    }

    // 地址槽位约定（团队规范，FPGA/系统联调）：RH_ADDR_SLOTS=1 生成槽位布局
    //   in0=X@0x0、in1=mask@0x1000_0000、out0=Y@0x7000_0000（gr_intlv 同步改槽宽/8=32MB）。
    // 注意：RTL TB 的 HBM 模型仅截 23bit，该类地址回卷互撞，槽位 case 仅供 FPGA 打包，
    //   不可用 run_rtl_test_v3.sh 验证（验证走 U280 runner）。
    const bool slots = aiacc::lsu::RotateHalfLsuOp::addr_slots_mode();

    // 真实 llama2 数据模式（RoPE 追踪流）：RH_X1_BIN/RH_X2_BIN 同时设置时，
    // tile 数取 1..2*RH_TOK_PER_SMC（每 token = 2 tile；不指定 RH_TILES 时默认满批）。
    // token 区间划分与 load_store_v3/rotary 对齐（RH_TOK_BASE 为本批 token 起点，
    // SPAN=512）：tile j of smc k = token(tok_base + k*tok_per_smc + j/2) 的行组 (j%2)。
    // 形状对照：单 tile=1、Decode=2（每 SMC 1 token）、Prefill=2*32=64（256 token）。
    if (aiacc::lsu::RotateHalfLsuOp::real_data_mode()) {
        const uint32_t tps = aiacc::lsu::RotateHalfLsuOp::real_tok_per_smc();
        const uint32_t need = 2u * tps;
        if (std::getenv("RH_TILES")) {
            if (tiles < 1 || tiles > need) {
                std::cerr << "ERROR: 真实数据模式下 RH_TILES(=" << tiles
                          << ") 必须在 [1, 2*RH_TOK_PER_SMC=" << need << "] 内\n";
                return 2;
            }
        } else {
            tiles = need;
        }
        std::cout << "[gen] 真实数据模式：X=zip(RH_X1_BIN|RH_X2_BIN)，每 SMC "
                  << tps << " token 切片（tiles=" << tiles << "/" << need
                  << "），tok_base="
                  << aiacc::lsu::RotateHalfLsuOp::real_tok_base() << std::endl;
    }

    bool ok;
    // 槽位模式与真实数据模式都统一走 multitile 组装：真实模式下单 tile
    // （tiles=1）也要用 multitile 路径才有真实数据切片（旧单 tile 路径只有 RNG）。
    if (slots || aiacc::lsu::RotateHalfLsuOp::real_data_mode()) {
        // 槽位模式：FPGA 没有 TB 的 512 stage / 1MB HBM 限制，上限为每 SMC 槽内切片容量
        // （32MB / 4096B = 8192 tile）。
        // 真实数据模式（紧凑布局）：上限沿用 TB 的 170 tile/批（与随机模式一致）。
        if (slots) {
            const uint32_t kSlotsMaxTiles = static_cast<uint32_t>(
                aiacc::lsu::RotateHalfLsuOp::SLOT_SMC_STRIDE /
                (aiacc::lsu::RotateHalfLsuOp::WORDS_PER_TILE * 16u));
            if (tiles > kSlotsMaxTiles) {
                std::cerr << "ERROR: RH_TILES=" << tiles << " 超出槽内每 SMC 切片容量 "
                          << kSlotsMaxTiles << " tile（32MB/槽内切片）。\n";
                return 2;
            }
            std::cout << "[gen] RH_ADDR_SLOTS=1：槽位布局（FPGA 专用，勿跑 RTL TB），"
                      << "tiles=" << tiles << " base_tile=" << base_tile << std::endl;
        } else if (tiles > 170) {
            std::cerr << "ERROR: RH_TILES=" << tiles << " > 170：单次仿真超过 TB 上限"
                      << "（MAX_MULTI_STAGES=512 需 3M<=512）。请分批，"
                      << "用 RH_BASE_TILE 定全局起点（如 170/170/170/2 四批）。\n";
            return 2;
        }
        ok = op.assemble_full_case_multitile_rh(tiles, base_tile);
    } else if (tiles > 1) {
        if (tiles > 170) {
            std::cerr << "ERROR: RH_TILES=" << tiles << " > 170：单次仿真超过 TB 上限"
                      << "（MAX_MULTI_STAGES=512 需 3M<=512）。请分批，"
                      << "用 RH_BASE_TILE 定全局起点（如 170/170/170/2 四批）。\n";
            return 2;
        }
        ok = op.assemble_full_case_multitile_rh(tiles, base_tile);
    } else {
        ok = op.assemble_full_case();
    }
    if (!ok) {
        std::cerr << "ERROR: assemble case failed (tiles=" << tiles << ")" << std::endl;
        return 1;
    }

    std::cout << "SUCCESS: RotateHalf LSU case at " << case_root
              << " words=" << words
              << " (" << (words / aiacc::lsu::RotateHalfLsuOp::ROW_WORDS)
              << " rows/tile, tiles=" << tiles << ")" << std::endl;
    return 0;
}
