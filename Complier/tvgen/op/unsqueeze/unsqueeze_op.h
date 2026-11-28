#ifndef UNSQUEEZE_OP_H
#define UNSQUEEZE_OP_H

/**
 * @file unsqueeze_op.h
 * @brief Unsqueeze 算子：在指定位置插入 size=1 的新维度。
 *
 * unsqueeze 是 Shape 类算子，只改变张量 shape metadata，不改变线性数据布局。
 * 硬件侧按连续数据搬运实现：
 *
 *   UR bank0 (input) --STB--> LSU buffer --LDB--> UR bank3 (output)
 */

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "../../app/app_json_parser.h"
#include "../common/op_base.h"
#include "../common/op_instructions_base.h"
#include "../common/op_registry.h"

namespace aiacc {
namespace op {

enum class UnsqueezeDataType : uint8_t {
    FP32 = 0,
    FP16 = 1
};

struct UnsqueezeOpParams {
    uint32_t para_n{1};
    uint32_t para_c{1};
    uint32_t para_h{1};
    uint32_t para_w{4};
    uint32_t para_dim{0};

    UnsqueezeDataType para_dtype{UnsqueezeDataType::FP32};

    uint8_t para_input_bank{0};
    uint16_t para_input_addr_bytes{0};
    uint8_t para_output_bank{3};
    uint16_t para_output_addr_bytes{0};

    uint32_t get_elems_per_word() const {
        return (para_dtype == UnsqueezeDataType::FP32) ? 4 : 8;
    }
};

struct UnsqueezeOpInstructions : public OpInstructionsBase {
    UnsqueezeDataType para_dtype{UnsqueezeDataType::FP32};
    uint32_t para_total_steps{0};
    uint32_t para_total_elements{0};
    uint32_t para_dim{0};
    uint8_t para_input_bank{0};
    uint16_t para_input_addr_bytes{0};
    uint8_t para_output_bank{3};
    uint16_t para_output_addr_bytes{0};

    std::vector<IqInstructionFile> get_iq_files() const override;
    std::string get_operator_name() const override { return "Unsqueeze"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override;
};

class UnsqueezeOp : public OpBase {
public:
    UnsqueezeOp() = default;
    ~UnsqueezeOp() = default;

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

    UnsqueezeOpInstructions compile(const UnsqueezeOpParams& para_params);
};

} // namespace op
} // namespace aiacc

#endif // UNSQUEEZE_OP_H
