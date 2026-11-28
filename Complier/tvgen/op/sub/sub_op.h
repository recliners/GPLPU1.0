#ifndef SUB_OP_H
#define SUB_OP_H

/**
 * @file sub_op.h
 * @brief FusedScaleSub operator: out = input - alpha * other
 *
 * Supported data types:
 * - FP32x4: 32-bit float, 4 lanes in parallel
 * - FP16x8: 16-bit float, 8 lanes in parallel
 *
 * Data flow (floating-point mode):
 * 1. UR read: input, other, alpha
 * 2. RtoVR route: alpha -> FPMUL_S0, other -> FPMUL_S1
 * 3. FPMUL: alpha * other
 * 4. RtoVR route: input -> FPADD_S0, FPMUL_D -> FPADD_S1
 * 5. FPADD/SUB: input - (alpha * other)
 * 6. RtoVR route: FPADD_D -> UVR_WDATA
 * 7. UR write: output
 */

#include <cstdint>
#include <vector>
#include <string>
#include <random>

#include "../../hal/aiacc_smi_iq.h"
#include "../../iq/modules/ur_iq.h"
#include "../../iq/modules/rtovr_iq.h"
#include "../../iq/modules/fpmul_iq.h"
#include "../../iq/modules/fpadd_iq.h"
#include "../common/op_instructions_base.h"
#include "../common/op_base.h"
#include "../common/op_registry.h"
#include "../../app/app_json_parser.h"

namespace aiacc {
namespace op {

// ==========================================
// Data type enumeration
// ==========================================

enum class SubDataType : uint8_t {
    FP32 = 0,      // FP32x4: four 32-bit floats per 128-bit word
    FP16 = 1       // FP16x8: eight 16-bit floats per 128-bit word
};

// ==========================================
// Sub operator parameters
// ==========================================

struct SubOpParams {
    // Tensor dimensions
    uint32_t para_n{1};
    uint32_t para_c{1};
    uint32_t para_h{1};
    uint32_t para_w{4};

    // Data type
    SubDataType para_dtype{SubDataType::FP32};

    // UR memory layout
    // input tensor
    uint8_t para_input_bank{0};
    uint8_t para_input_addr{0};

    // other tensor
    uint8_t para_other_bank{1};
    uint8_t para_other_addr{0};

    // alpha parameter (broadcast, shape=[W])
    uint8_t para_alpha_bank{2};
    uint8_t para_alpha_addr{0};

    // output tensor
    uint8_t para_output_bank{3};
    uint8_t para_output_addr{0};

    // Return the number of tensor elements packed in one 128-bit UR word.
    uint32_t get_elems_per_word() const {
        switch (para_dtype) {
            case SubDataType::FP32:  return 4;   // 128bit / 32bit = 4
            case SubDataType::FP16:  return 8;   // 128bit / 16bit = 8
            default: return 4;
        }
    }
};

// ==========================================
// Sub operator micro-instruction sequence
// ==========================================

struct SubOpInstructions : public OpInstructionsBase {
    // Original UR read/write CRUs used when extracting per-port CODE fields.
    std::vector<iq::UrCru> para_ur_read_crus;
    std::vector<iq::UrCru> para_ur_write_crus;

    // RtoVR routing instructions (240bit = 8x32bit words)
    //   Stage 1: alpha,other -> FPMUL
    //   Stage 2: input,fpmul_d -> FPADD
    //   Stage 3: fpadd_d -> UR_WDATA
    std::vector<uint32_t> para_rtovr_stage1;
    std::vector<uint32_t> para_rtovr_stage2;
    std::vector<uint32_t> para_rtovr_stage3;

    // Floating-point unit instructions
    uint16_t para_fpmul_inst{0};  // FPMUL instruction (8bit: base 3bit + smc_id_en 5bit)
    uint16_t para_fpadd_inst{0};  // FPADD instruction (10bit: base 5bit + smc_id_en 5bit)

    // Data type marker
    SubDataType para_dtype{SubDataType::FP32};

    // Statistics
    uint32_t para_total_steps{0};
    uint32_t para_total_elements{0};

    // Nested loop parameters
    uint16_t para_embed_loops{0};  // Outer loop count (N*C*H)
    uint16_t para_inner_loops{0};  // Inner loop count (W/elems_per_word)

    // Bank conflict resolution: multi-slot scheduling
    uint8_t para_num_slots{1};  // Number of slots needed (1 = no conflict; 2+ = conflicts, multi-slot required)
    // Per-slot access assignment (used in multi-slot mode)
    // slot_access[slot_id] = {input_slot, other_slot, alpha_slot, output_slot}
    // 0xFF means the slot does not access that tensor
    struct SlotAccess {
        uint8_t input_slot{0xFF};
        uint8_t other_slot{0xFF};
        uint8_t alpha_slot{0xFF};
        uint8_t output_slot{0xFF};
        bool has_compute{false};
    };
    std::vector<SlotAccess> para_slot_accesses;  // Access info for each slot
    // EMBED mode: per-port slot assignment (ports on the same bank go to different slots)
    // port_slots[0]=r0(input), [1]=r1(other), [2]=r2(alpha), [3]=w0(output)
    uint8_t para_port_slots[4] = {0, 0, 0, 0};

    // Implement the base class interface
    std::vector<IqInstructionFile> get_iq_files() const override;
    std::string get_operator_name() const override { return "FusedScaleSub"; }
    uint32_t get_total_steps() const override { return para_total_steps; }
    uint32_t get_total_elements() const override { return para_total_elements; }
    std::vector<uint8_t> serialize() const override;
};

// ==========================================
// Sub operator compiler
// ==========================================

class SubOp : public OpBase {
public:
    SubOp() = default;
    ~SubOp() = default;

    // Implement the OpBase interface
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

    // Original method kept for internal use
    SubOpInstructions compile(const SubOpParams& para_params);

private:
    // Note: the following functions have been moved to standalone modules
    // and are no longer declared here:
    // - Bank conflict resolution: sub_op_bank_conflict.h
    // - UR micro-instruction generation: sub_op_ur_inst.h
    // - RtoVR routing micro-instruction generation: sub_op_rtovr_inst.h
    // - Compute-unit micro-instruction generation: sub_op_compute_inst.h
};

// ==========================================
// Helper functions
// ==========================================

void print_sub_instructions(const SubOpInstructions& para_insts);

} // namespace op
} // namespace aiacc

#endif // SUB_OP_H
