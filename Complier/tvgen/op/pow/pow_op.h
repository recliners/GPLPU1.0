#ifndef POW_OP_H
#define POW_OP_H

/**
 * @file pow_op.h
 * @brief Pow 算子第一阶段：仅支持 FP32 的 x^2，且仅支持无 bank 冲突路径。
 */

#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "../../app/app_json_parser.h"
#include "../../hal/aiacc_smi_iq.h"
#include "../../iq/modules/fpmul_iq.h"
#include "../../iq/modules/ur_iq.h"
#include "../common/op_base.h"
#include "../common/op_instructions_base.h"
#include "../common/op_registry.h"

namespace aiacc {
namespace op {

enum class PowDataType : uint8_t {
    FP32 = 0
};

enum class PowBankMode : uint8_t {
    DIFF_BANK = 0,
    SAME_BANK = 1
};

struct PowOpParams {
    uint32_t para_n{1};
    uint32_t para_c{1};
    uint32_t para_h{1};
    uint32_t para_w{4};
    PowDataType para_dtype{PowDataType::FP32};

    uint8_t para_input_bank{0};
    uint8_t para_input_addr{0};
    uint8_t para_output_bank{2};
    uint8_t para_output_addr{0};
    uint8_t para_smc_id_en{7};

    uint32_t get_elems_per_word() const { return 4u; }

    bool is_same_bank() const { return para_input_bank == para_output_bank; }

    PowBankMode get_bank_mode() const {
        return is_same_bank() ? PowBankMode::SAME_BANK : PowBankMode::DIFF_BANK;
    }
};

struct PowOpInstructions : public OpInstructionsBase {
    std::vector<iq::UrCru> para_ur_read_crus;
    std::vector<iq::UrCru> para_ur_write_crus;
    std::vector<std::pair<uint8_t, uint8_t>> para_rtovr_routes;  // (target_port, src_id)
    uint8_t para_fpmul_inst{0};

    PowDataType para_dtype{PowDataType::FP32};
    uint32_t para_total_steps{0};
    uint32_t para_total_elements{0};
    uint32_t para_total_cycles{0};
    uint16_t para_embed_loops{0};
    uint16_t para_inner_loops{0};
    PowBankMode para_bank_mode{PowBankMode::DIFF_BANK};
    uint8_t para_num_slots{1};  // 第一阶段固定 1（无 bank 冲突）

    uint8_t para_input_bank{0};
    uint8_t para_output_bank{0};
    uint8_t para_input_addr{0};
    uint8_t para_output_addr{0};

    // VIN/VOUT CRU 的 6bit code：{smc_id_en[4:0], vld}，8 SMC 广播时 smc_id_en=7
    uint8_t para_smc_id_en{7};

    std::vector<IqInstructionFile> get_iq_files() const override;
    std::string get_operator_name() const override { return "PowTensorScalar"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override;
};

class PowOp : public OpBase {
public:
    PowOp() = default;
    ~PowOp() = default;

    std::string get_name() const override;
    OpInstructionsBase* compile(const app::AppOperatorRequest& req) override;
    bool calculate_golden(const app::AppOperatorRequest& req,
                          std::vector<uint8_t>& golden_bin) override;
    bool generate_data(const app::AppOperatorRequest& req,
                       std::vector<uint8_t>& input_bin,
                       std::vector<uint8_t>& other_bin,
                       std::vector<uint8_t>& alpha_bin) override;
    void fill_random_request(app::AppOperatorRequest& req,
                             std::mt19937& rng,
                             std::uniform_real_distribution<float>& data_dist,
                             const std::string& dtype_str) override;

    PowOpInstructions compile(const PowOpParams& params);

private:
    PowOpParams parse_request(const app::AppOperatorRequest& req);
};

void print_pow_instructions(const PowOpInstructions& insts);

}  // namespace op
}  // namespace aiacc

#endif  // POW_OP_H
