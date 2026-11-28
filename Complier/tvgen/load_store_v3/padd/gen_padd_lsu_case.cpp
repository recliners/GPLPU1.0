/**
 * @file gen_padd_lsu_case.cpp
 * @brief 纯 Add（out = in0 + in1, fp16×8）LSU 多 stage 用例生成器。
 *
 * 用法（run_rtl_test_v3.sh padd 调用）：
 *   gen_padd_lsu_case <case_root> <hbm_init_dir> <seed>
 *
 * 环境变量：
 *   PADD_TASK=1|2|3|4 任务选择（默认 2）
 *       任务1: in0 1x32x256x256 fp16 + in1 1x1x256x256（C 维广播，in1 取模 8192 words）
 *              每 SMC 32768 words，超过 TB 1MB HBM 窗口，拆 2 个 run；
 *       任务2: in0/in1 1x256x4096 fp16 elementwise，每 SMC 16384 words，单 run；
 *       任务3: in0 1x32x1x256 + in1 1x1x1x256（C 维广播，in1 取模 32 words）
 *              每 SMC 真实 128 words，补零 pad 到 1 个 tile（256 words），
 *              in1 的 32-word 模式在 HBM 区复制 8 份填满 256-word 窗口；
 *       任务4: in0/in1 1x1x4096 fp16 elementwise，每 SMC 真实 64 words，
 *              补零 pad 到 1 个 tile。
 *       pad 区自洽：in0=0，golden 与 RTL 对同一输入逐位一致；有效输出为每 SMC
 *       前 128（任务3）/ 64（任务4）words。
 *   PADD_RUN=0|1      任务1 的 run 序号（run0=C 前半, run1=C 后半；默认 0）
 *   PADD_TILES=N      覆盖每 SMC tile 数（冒烟用小数；0=按任务默认）
 *
 * 地址说明：规格书固定地址（in0@0x0 in1@0x1000_0000 out0@0x7000_0000
 * out1@0x8000_0000）在 multi_stage TB 里不可用 —— TB 的 HBM 模型是每 SMC
 * 65536×128bit = 1MB 稠密 RAM，地址必须 < 0x100000。仿真用紧凑映射：
 *   in0@0x0  in1@0x40000  out@0x80000
 * stage 的 gr_base 是显式参数，将来 FPGA 流程换地址只改这三行。
 */
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../../app/fp16_utils.h"
#include "padd_lsu_op.h"

namespace {

uint32_t env_u32(const char* name, uint32_t dflt) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? static_cast<uint32_t>(std::strtoul(v, nullptr, 0))
                                          : dflt;
}

// 生成 count 个 fp16 随机数（bit 流），值域 [-2, 2) 避免加法溢出 inf
std::vector<uint16_t> gen_fp16_data(size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<uint16_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = aiacc::app::float32_to_float16(dist(rng));
    }
    return out;
}

// 小任务用：把全局真实张量按 SMC 连续切片，每片尾部补零到 padded_words/SMC。
// 返回布局 [smc][padded_words*8 elems]，与 assemble 里 gw = smc*total + w 的
// 索引方式一致；real_words_per_smc 之后的 pad 区为 0。
std::vector<uint16_t> pad_per_smc(const std::vector<uint16_t>& real,
                                  uint32_t real_words_per_smc,
                                  uint32_t padded_words_per_smc,
                                  uint32_t num_smc) {
    std::vector<uint16_t> out(static_cast<size_t>(num_smc) * padded_words_per_smc * 8, 0);
    const size_t real_elems = static_cast<size_t>(real_words_per_smc) * 8;
    for (uint32_t k = 0; k < num_smc; ++k) {
        std::copy(real.begin() + static_cast<size_t>(k) * real_elems,
                  real.begin() + static_cast<size_t>(k + 1) * real_elems,
                  out.begin() + static_cast<size_t>(k) * padded_words_per_smc * 8);
    }
    return out;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <case_root> <hbm_init_dir> <seed>\n";
        return 1;
    }
    const std::string case_root = argv[1];
    const std::string hbm_dir = argv[2];
    const uint32_t seed = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 0));

    const uint32_t task = env_u32("PADD_TASK", 2);
    const uint32_t run = env_u32("PADD_RUN", 0);
    const uint32_t tiles_ovr = env_u32("PADD_TILES", 0);

    aiacc::lsu::PaddCaseSpec spec;
    spec.in0_base = 0x0;
    spec.in1_base = 0x40000;
    spec.out_base = 0x80000;
    spec.tile_words = 256;

    std::mt19937 rng(seed);
    std::vector<uint16_t> in0_bits, in1_bits;

    if (task == 2) {
        // 1x256x4096 fp16 elementwise：全局 131072 words，每 SMC 16384
        const size_t elems = 1048576;
        spec.words_per_smc_total = 16384;
        spec.run_word_offset = 0;
        spec.tiles_per_smc = tiles_ovr != 0 ? tiles_ovr : 64;
        spec.in1_cycle_words = 0;
        in0_bits = gen_fp16_data(elems, rng);
        in1_bits = gen_fp16_data(elems, rng);
    } else if (task == 3) {
        // 1x32x1x256 + 1x1x1x256（C 维广播）：全局 in0 1024 words（128/SMC），
        // in1 32 words。每 SMC 补零到 1 tile（256 words）；in1 周期 32 < tile，
        // HBM 区按周期复制填满 256-word 窗口（in1_hbm_words=256）。
        // 取模一致性：(smc*256 + w) % 32 == (smc*128 + w) % 32（256≡0, 128≡0 mod 32）。
        spec.words_per_smc_total = 256;
        spec.run_word_offset = 0;
        spec.tiles_per_smc = tiles_ovr != 0 ? tiles_ovr : 1;
        spec.in1_cycle_words = 32;
        spec.in1_hbm_words = 256;
        in0_bits = pad_per_smc(gen_fp16_data(8192, rng), 128, 256, 8);
        in1_bits = gen_fp16_data(256, rng);
    } else if (task == 4) {
        // 1x1x4096 elementwise：全局 512 words（64/SMC），补零到 1 tile。
        spec.words_per_smc_total = 256;
        spec.run_word_offset = 0;
        spec.tiles_per_smc = tiles_ovr != 0 ? tiles_ovr : 1;
        spec.in1_cycle_words = 0;
        in0_bits = pad_per_smc(gen_fp16_data(4096, rng), 64, 256, 8);
        in1_bits = pad_per_smc(gen_fp16_data(4096, rng), 64, 256, 8);
    } else {
        // 任务1：in0 1x32x256x256（全局 262144 words，每 SMC 32768），
        // in1 1x1x256x256（8192 words，C 维广播取模）。拆 2 run，每 run 64 tile/SMC。
        if (run > 1) {
            std::cerr << "PADD_RUN must be 0 or 1 for task 1\n";
            return 1;
        }
        spec.words_per_smc_total = 32768;
        spec.run_word_offset = run * 16384;
        spec.tiles_per_smc = tiles_ovr != 0 ? tiles_ovr : 64;
        spec.in1_cycle_words = 8192;
        in0_bits = gen_fp16_data(2097152, rng);
        in1_bits = gen_fp16_data(65536, rng);
    }

    spec.in0_bits = &in0_bits;
    spec.in1_bits = &in1_bits;

    aiacc::lsu::LsuCaseConfig cfg;
    cfg.case_name = "padd_lcs";
    cfg.case_root = case_root;
    cfg.hbm_init_dir = hbm_dir;
    cfg.seed_base = seed;

    aiacc::lsu::PaddLsuOp op;
    op.set_case_config(cfg);
    try {
        if (!op.assemble_padd_case(spec)) return 1;
    } catch (const std::exception& e) {
        std::cerr << "[padd] error: " << e.what() << "\n";
        return 1;
    }
    std::cout << "[padd] task=" << task << " run=" << run
              << " tiles=" << spec.tiles_per_smc << " seed=" << seed << "\n";
    return 0;
}
