#include "add_lsu_op.h"

#include <algorithm>
#include <cstring>
#include <experimental/filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <stdexcept>

#include "../../app/fp16_utils.h"
#include "../../iq/iq_id_defs.h"
#include "../../iq/modules/fptofp_iq.h"
#include "../../iq/modules/ur_iq.h"
#include "../../op/add/add_op_constants.h"
#include "../../op/add/ur_code_extractor.h"

namespace aiacc {
namespace lsu {
namespace {

namespace fs = std::experimental::filesystem;

constexpr uint32_t kHeaderBits = 41;
constexpr uint32_t kBitsEmbed = 3;
constexpr uint32_t kBitsEmbedEnd = 6;
constexpr uint32_t kBitsLoops = 10;
constexpr uint32_t kBitsCond = 7;
constexpr uint32_t kBitsDly = 3;
constexpr uint32_t kBitsInc = 4;
constexpr uint32_t kBitsIncEmbed = 6;
constexpr uint8_t kNoEmbed = (1u << kBitsEmbed) - 1u;
constexpr uint32_t kRtovrIqBase = 28;
constexpr uint32_t kFptofpStartupSlack = 20;

std::string stage_iq_name(const std::string& name) {
    if (name == "ldbaxi") return "ldb_axi";
    if (name == "stbaxi") return "stb_axi";
    return name;
}

void write_stage_iqs(const fs::path& stage_dir,
                     const std::vector<op::IqInstructionFile>& files) {
    struct Entry {
        uint32_t width_bits{0};
        std::vector<uint8_t> data;
    };
    std::map<std::string, Entry> merged;
    for (const auto& file : files) {
        auto& entry = merged[stage_iq_name(file.para_iq_name)];
        if (entry.width_bits == 0) entry.width_bits = file.para_width_bits;
        if (entry.width_bits != file.para_width_bits) {
            throw std::runtime_error("IQ width mismatch in add multi-stage output");
        }
        entry.data.insert(entry.data.end(), file.para_data.begin(), file.para_data.end());
    }
    fs::create_directories(stage_dir);
    for (const auto& pair : merged) {
        const auto& name = pair.first;
        const auto& entry = pair.second;
        std::ofstream output(stage_dir / ("iq_" + name + ".hex"));
        if (!output) throw std::runtime_error("cannot write add IQ stage");
        const uint32_t inst_bytes = (entry.width_bits + 7u) / 8u;
        for (uint32_t off = 0; off < entry.data.size(); off += inst_bytes) {
            for (uint32_t byte = 0; byte < inst_bytes; ++byte) {
                output << std::hex << std::setfill('0') << std::setw(2)
                       << static_cast<unsigned>(entry.data[off + byte]);
            }
            output << '\n';
        }
    }
}

uint64_t pack_header_bits(uint8_t vld,
                          uint8_t jump,
                          uint8_t embed,
                          uint16_t loops,
                          uint8_t cond,
                          uint8_t dly,
                          uint8_t inc,
                          uint8_t embed_end_bits,
                          uint8_t inc_embed_bits) {
    uint64_t bits = 0;
    uint32_t pos = 0;
    const uint8_t embed_end = (embed == 0) ? (embed_end_bits & ((1u << kBitsEmbedEnd) - 1u)) : 0u;
    const uint8_t inc_embed = (embed == 0) ? (inc_embed_bits & ((1u << kBitsIncEmbed) - 1u)) : 0u;

    bits |= static_cast<uint64_t>(inc_embed) << pos; pos += kBitsIncEmbed;
    bits |= static_cast<uint64_t>(inc & ((1u << kBitsInc) - 1u)) << pos; pos += kBitsInc;
    bits |= static_cast<uint64_t>(dly & ((1u << kBitsDly) - 1u)) << pos; pos += kBitsDly;
    bits |= static_cast<uint64_t>(cond & ((1u << kBitsCond) - 1u)) << pos; pos += kBitsCond;
    bits |= static_cast<uint64_t>(loops & ((1u << kBitsLoops) - 1u)) << pos; pos += kBitsLoops;
    bits |= static_cast<uint64_t>(embed_end) << pos; pos += kBitsEmbedEnd;
    bits |= static_cast<uint64_t>(embed & ((1u << kBitsEmbed) - 1u)) << pos; pos += kBitsEmbed;
    bits |= static_cast<uint64_t>(jump & 1u) << pos; pos += 1;
    bits |= static_cast<uint64_t>(vld & 1u) << pos;
    return bits;
}

std::vector<uint8_t> make_smi_instruction(uint8_t vld,
                                          uint8_t jump,
                                          uint8_t embed,
                                          uint16_t loops,
                                          uint8_t cond,
                                          uint8_t dly,
                                          uint8_t inc,
                                          uint8_t embed_end_bits,
                                          uint8_t inc_embed_bits,
                                          uint64_t code,
                                          uint32_t code_bits) {
    const uint64_t header = pack_header_bits(vld, jump, embed, loops, cond, dly, inc,
                                             embed_end_bits, inc_embed_bits);
    const uint32_t total_bits = kHeaderBits + code_bits;
    const uint32_t num_bytes = (total_bits + 7u) / 8u;
    std::vector<uint8_t> bytes(num_bytes, 0);
    const unsigned __int128 inst =
        (static_cast<unsigned __int128>(header) << code_bits) |
        static_cast<unsigned __int128>(code);
    for (uint32_t i = 0; i < num_bytes; ++i) {
        const uint32_t shift = (num_bytes - 1u - i) * 8u;
        bytes[i] = static_cast<uint8_t>((inst >> shift) & 0xffu);
    }
    return bytes;
}

void append_inst(op::IqInstructionFile& file,
                 uint8_t vld,
                 uint8_t jump,
                 uint8_t embed,
                 uint16_t loops,
                 uint8_t dly,
                 uint8_t inc,
                 uint64_t code,
                 uint32_t code_bits,
                 uint8_t embed_end_bits = 0,
                 uint8_t inc_embed_bits = 0) {
    const auto inst = make_smi_instruction(vld, jump, embed, loops, 0, dly, inc,
                                           embed_end_bits, inc_embed_bits,
                                           code, code_bits);
    file.para_data.insert(file.para_data.end(), inst.begin(), inst.end());
}

void append_start_delay(op::IqInstructionFile& file, uint32_t cycles, uint32_t code_bits) {
    constexpr uint32_t kCyclesPerMaxDelayInst = 1u << kBitsDly;
    constexpr uint8_t kMaxDelay = kCyclesPerMaxDelayInst - 1u;

    // One valid instruction consumes its execute cycle in addition to dly.
    // Encode long startup waits compactly so the prefix cannot overflow the IQ.
    while (cycles >= kCyclesPerMaxDelayInst) {
        append_inst(file, 1, 0, kNoEmbed, 0, kMaxDelay, 0, 0, code_bits);
        cycles -= kCyclesPerMaxDelayInst;
    }
    if (cycles != 0) {
        append_inst(file, 1, 0, kNoEmbed, 0,
                    static_cast<uint8_t>(cycles - 1u), 0, 0, code_bits);
    }
}

void prepend_start_delay(op::IqInstructionFile& file, uint32_t cycles) {
    if (cycles == 0) return;
    op::IqInstructionFile prefix;
    prefix.para_iq_id = file.para_iq_id;
    prefix.para_iq_name = file.para_iq_name;
    prefix.para_width_bits = file.para_width_bits;
    append_start_delay(prefix, cycles, file.para_width_bits - kHeaderBits);
    file.para_data.insert(file.para_data.begin(), prefix.para_data.begin(), prefix.para_data.end());
}

uint32_t ur_read_code(uint8_t bank, uint8_t addr) {
    iq::UrCru cru;
    cru.para_re[3] = true;
    cru.para_raddr[3].bank = bank;
    cru.para_raddr[3].addr_word = addr;
    return op::extract_ur_read_port3_code(cru);
}

uint64_t ur_write_code(uint8_t bank, uint8_t addr) {
    iq::UrCru cru;
    cru.para_we[1] = true;
    cru.para_waddr[1].bank = bank;
    cru.para_waddr[1].addr_word = addr;
    cru.para_wbe[1] = 0xffffu;
    return op::extract_ur_write_port1_code(cru);
}

uint8_t rtovr_code(uint8_t input_select) {
    return static_cast<uint8_t>(((input_select & 0x3fu) << 1) | 1u);
}

uint16_t fptofp_code(bool src_high) {
    iq::FpToFpCru cru;
    cru.para_inst_valid = true;
    cru.para_src_is_32b = false;
    cru.para_dst_is_32b = true;
    cru.para_src_high = src_high;
    cru.para_dst_high = false;
    return static_cast<uint16_t>((31u << 5) | iq::FpToFpIq::pack_cru_fptofp(cru));
}

void append_fptofp_end(op::IqInstructionFile& file, uint32_t code_bits) {
    // smi_iq_iic recognizes JUMP only when both JUMP and VLD are asserted.
    // Keeping VLD low makes the nested queue look empty one iteration early.
    append_inst(file, 1, 1, kNoEmbed, 0, 0, 0, 0, code_bits);
}

std::vector<op::IqInstructionFile> generate_fptofp_other_iq_files(
    uint32_t source_words,
    uint8_t source_bank,
    uint8_t temp_bank) {
    std::vector<op::IqInstructionFile> files;
    if (source_words == 0) return files;

    op::IqInstructionFile ur_r3{iq::IQ_ID_UR_RDATA_3, "ur-r3", 41 + 17, {}};
    op::IqInstructionFile ur_w1{iq::IQ_ID_UR_WDATA_1, "ur-w1", 41 + 33, {}};
    op::IqInstructionFile rtovr_to_fptofp{kRtovrIqBase + op::RTOVR_OUT_DVR_FPTOFP_S,
                                          "rtovr-" + std::to_string(op::RTOVR_OUT_DVR_FPTOFP_S),
                                          41 + 7, {}};
    op::IqInstructionFile rtovr_to_ur{kRtovrIqBase + op::RTOVR_OUT_UVR_WDATA_1,
                                      "rtovr-" + std::to_string(op::RTOVR_OUT_UVR_WDATA_1),
                                      41 + 7, {}};
    op::IqInstructionFile fptofp{iq::IQ_ID_FP_TO_FP, "fptofp", 41 + 10, {}};

    append_start_delay(fptofp, 1, 10);
    append_start_delay(rtovr_to_ur, 2, 7);
    append_start_delay(ur_w1, 5, 33);

    // The conversion path needs one inclusive-loop flush iteration so its
    // final registered FP32 vector reaches RtoVR. UR-W1 must consume only the
    // 2*N valid vectors, otherwise its extra pair wraps to bank4[0:1].
    const uint16_t pipeline_loops = static_cast<uint16_t>(source_words);
    const uint16_t writer_loops = static_cast<uint16_t>(source_words - 1u);
    constexpr uint8_t kOuterLoop = 1;
    constexpr uint8_t kEmbedBody = 0;
    constexpr uint8_t kEndBody = 1;
    constexpr uint8_t kUseOuterIncrement = 1;

    // One outer-loop iteration handles one packed FP16 source word. The two
    // body slots convert its low and high halves without overflowing the IQ.
    append_inst(ur_r3, 1, 0, kOuterLoop, pipeline_loops, 0, 1, 0, 17);
    append_inst(ur_r3, 1, 0, kEmbedBody, 0, 0, 0,
                ur_read_code(source_bank, 0), 17, 0, kUseOuterIncrement);
    append_inst(ur_r3, 1, 0, kEmbedBody, 0, 0, 0,
                ur_read_code(source_bank, 0), 17, kEndBody, kUseOuterIncrement);

    append_inst(rtovr_to_fptofp, 1, 0, kOuterLoop, pipeline_loops, 0, 0, 0, 7);
    append_inst(rtovr_to_fptofp, 1, 0, kEmbedBody, 0, 0, 0,
                rtovr_code(op::RTOVR_IN_UR_RDATA_3), 7, 0, 0);
    append_inst(rtovr_to_fptofp, 1, 0, kEmbedBody, 0, 0, 0,
                rtovr_code(op::RTOVR_IN_UR_RDATA_3), 7, kEndBody, 0);

    append_inst(fptofp, 1, 0, kOuterLoop, pipeline_loops, 0, 0, 0, 10);
    append_inst(fptofp, 1, 0, kEmbedBody, 0, 0, 0,
                fptofp_code(true), 10, 0, 0);
    append_inst(fptofp, 1, 0, kEmbedBody, 0, 0, 0,
                fptofp_code(false), 10, kEndBody, 0);

    append_inst(rtovr_to_ur, 1, 0, kOuterLoop, pipeline_loops, 0, 0, 0, 7);
    append_inst(rtovr_to_ur, 1, 0, kEmbedBody, 0, 0, 0,
                rtovr_code(op::RTOVR_IN_DR_FPTOFP_D), 7, 0, 0);
    append_inst(rtovr_to_ur, 1, 0, kEmbedBody, 0, 0, 0,
                rtovr_code(op::RTOVR_IN_DR_FPTOFP_D), 7, kEndBody, 0);

    append_inst(ur_w1, 1, 0, kOuterLoop, writer_loops, 0, 2, 0, 33);
    append_inst(ur_w1, 1, 0, kEmbedBody, 0, 0, 0,
                ur_write_code(temp_bank, 0), 33, 0, kUseOuterIncrement);
    append_inst(ur_w1, 1, 0, kEmbedBody, 0, 0, 0,
                ur_write_code(temp_bank, 1), 33, kEndBody, kUseOuterIncrement);

    append_fptofp_end(ur_r3, 17);
    // Do not append the generic JUMP terminator to UR-W1: after the nested
    // loop it replays the final two write bodies, wraps the micro-address,
    // and overwrites bank4[0:1].  The IQ naturally drains at its instruction
    // count once the 2*source_words body writes have completed.
    append_fptofp_end(rtovr_to_fptofp, 7);
    append_fptofp_end(rtovr_to_ur, 7);
    append_fptofp_end(fptofp, 10);

    files.push_back(std::move(ur_r3));
    files.push_back(std::move(ur_w1));
    files.push_back(std::move(rtovr_to_fptofp));
    files.push_back(std::move(rtovr_to_ur));
    files.push_back(std::move(fptofp));
    return files;
}

std::vector<uint8_t> unpack_fptofp_other_to_fp32(const std::vector<uint8_t>& packed_fp16) {
    std::vector<uint8_t> fp32;
    fp32.reserve((packed_fp16.size() / sizeof(uint16_t)) * sizeof(float));
    for (size_t word_byte = 0; word_byte + 15 < packed_fp16.size(); word_byte += 16) {
        uint16_t lanes[8]{};
        for (uint32_t lane = 0; lane < 8; ++lane) {
            std::memcpy(&lanes[lane], packed_fp16.data() + word_byte + lane * sizeof(uint16_t),
                        sizeof(uint16_t));
        }
        const uint32_t order[8] = {0, 2, 4, 6, 1, 3, 5, 7};
        for (uint32_t index = 0; index < 8; ++index) {
            const float value = app::float16_to_float32(lanes[order[index]]);
            uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            fp32.push_back(static_cast<uint8_t>(bits & 0xffu));
            fp32.push_back(static_cast<uint8_t>((bits >> 8) & 0xffu));
            fp32.push_back(static_cast<uint8_t>((bits >> 16) & 0xffu));
            fp32.push_back(static_cast<uint8_t>((bits >> 24) & 0xffu));
        }
    }
    return fp32;
}

} // namespace

LsuComputeDesc AddLsuOp::default_compute_desc() {
    LsuComputeDesc d;
    d.inputs["alpha"] = {2, 0, 1};
    d.inputs["input"] = {0, 0, 255};
    d.inputs["other"] = {1, 0, 255};
    d.output = {3, 0, 255};
    d.num_smc = 8;
    d.smc_id_en = 7;
    d.gr_intlv_addr = 0x10000000ULL;
    // Match the proven IP/mul transport protocol.  Add's arithmetic IQs stay
    // unchanged; only HBM <-> UR traffic uses the completion-safe bulk path.
    d.bulk_mode = true;
    return d;
}

op::AddOpParams AddLsuOp::build_add_params_for_tile(
    uint16_t word_offset, uint16_t word_count) const {
    const auto input_it = desc_.inputs.find("input");
    const auto other_it = desc_.inputs.find("other");
    const auto alpha_it = desc_.inputs.find("alpha");
    if (input_it == desc_.inputs.end() ||
        other_it == desc_.inputs.end() ||
        alpha_it == desc_.inputs.end() ||
        static_cast<uint32_t>(word_offset) + word_count > desc_.output.word_count) {
        throw std::runtime_error("invalid add compute tile");
    }

    op::AddOpParams params;
    params.para_dtype = compute_config_.w == 0
        ? op::AddDataType::FP32 : compute_config_.dtype;
    params.para_n = 1;
    params.para_c = 1;
    params.para_h = 1;
    params.para_w = word_count * params.get_elems_per_word();
    params.para_other_broadcast = compute_config_.other_broadcast;
    params.para_input_bank = input_it->second.bank;
    params.para_input_addr = static_cast<uint8_t>(input_it->second.word_offset + word_offset);
    params.para_other_bank = compute_config_.override_other_bank
        ? compute_config_.other_bank
        : other_it->second.bank;
    const uint16_t other_addr = compute_config_.override_other_bank
        ? compute_config_.other_addr
        : static_cast<uint8_t>(other_it->second.word_offset);
    params.para_other_addr = static_cast<uint8_t>(other_addr +
        (params.para_other_broadcast ? 0 : word_offset));
    params.para_alpha_bank = alpha_it->second.bank;
    params.para_alpha_addr = static_cast<uint8_t>(alpha_it->second.word_offset);
    params.para_output_bank = desc_.output.bank;
    params.para_output_addr = static_cast<uint8_t>(desc_.output.word_offset + word_offset);
    return params;
}

std::vector<op::IqInstructionFile> AddLsuOp::generate_compute_iq_files() const {
    const auto other_it = desc_.inputs.find("other");
    if (other_it == desc_.inputs.end()) return {};

    op::AddOp add_op;
    auto insts = add_op.compile(
        build_add_params_for_tile(0, desc_.output.word_count));
    auto add_files = insts.get_iq_files();
    if (!compute_config_.use_fptofp_other) {
        return add_files;
    }

    const uint32_t source_words = compute_config_.fptofp_source_words != 0
        ? compute_config_.fptofp_source_words
        : other_it->second.word_count;
    const uint32_t delay_cycles = compute_config_.add_start_delay_cycles != 0
        ? compute_config_.add_start_delay_cycles
        : source_words * 2u + kFptofpStartupSlack;
    for (auto& file : add_files) {
        uint32_t file_delay = delay_cycles;
        // FPTOfP makes FPADD result word 0 arrive one issue cycle after the
        // normal W0 schedule.  Delay W0 once so UR address 0 captures it.
        if (file.para_iq_id == iq::IQ_ID_UR_WDATA_0) {
            ++file_delay;
        }
        prepend_start_delay(file, file_delay);
    }

    auto fptofp_files = generate_fptofp_other_iq_files(source_words,
                                                       compute_config_.fptofp_source_bank,
                                                       compute_config_.fptofp_temp_bank);
    fptofp_files.insert(fptofp_files.end(),
                        std::make_move_iterator(add_files.begin()),
                        std::make_move_iterator(add_files.end()));
    return fptofp_files;
}

bool AddLsuOp::assemble_full_case_multistage() const {
    if (!LsuOpBase::assemble_full_case_multistage()) return false;

    const uint16_t total_words = desc_.output.word_count;
    if (total_words == 0) throw std::runtime_error("add output has zero words");
    const uint16_t tile_words = std::max<uint16_t>(
        1, std::min<uint16_t>(compute_tile_words_, total_words));
    const fs::path stage_root = fs::path(cfg_.case_root) / "smi_iq_inst";
    fs::remove_all(stage_root);

    write_stage_iqs(stage_root / "stage_0", generate_load_iq_files());

    // FP16 residuals first convert `other` into bank 4 and then execute the
    // FP32 add.  Do not put both pipelines in one RDI batch: their combined
    // queue set never emits a batch-done interrupt.  The conversion and Add
    // therefore have independent completion interrupts; Add still retains the
    // UR-read settle stage before STB can observe bank 3.
    if (compute_config_.use_fptofp_other) {
        const auto other_it = desc_.inputs.find("other");
        if (other_it == desc_.inputs.end()) {
            throw std::runtime_error("residual add is missing other input");
        }
        const uint32_t source_words = compute_config_.fptofp_source_words != 0
            ? compute_config_.fptofp_source_words
            : other_it->second.word_count;
        const auto convert = generate_fptofp_other_iq_files(
            source_words, compute_config_.fptofp_source_bank,
            compute_config_.fptofp_temp_bank);
        write_stage_iqs(stage_root / "stage_1", convert);

        op::AddOp add_op;
        const auto compute = add_op.compile(
            build_add_params_for_tile(0, total_words)).get_iq_files();
        write_stage_iqs(stage_root / "stage_2", compute);
        const auto wait = std::find_if(
            compute.begin(), compute.end(), [](const op::IqInstructionFile& file) {
                return file.para_iq_name == "ur-r0";
            });
        if (wait == compute.end()) {
            throw std::runtime_error("cannot build residual compute-to-store wait stage");
        }
        write_stage_iqs(stage_root / "stage_3", {*wait});
        write_stage_iqs(stage_root / "stage_4", generate_store_iq_files());
        return true;
    }

    // Sparse RtoVR cannot stream the fused expression while VIN0 alternates
    // between alpha and input.  Use two fixed-route vector passes instead:
    //   stage_1: alpha * other -> bank4
    //   stage_2: input + bank4 -> output bank
    // Both passes cover the complete tensor with one IQ loop each.
    op::AddOp add_op;
    auto mul_params = build_add_params_for_tile(0, total_words);
    mul_params.para_output_bank = 4;
    mul_params.para_output_addr = 0;
    write_stage_iqs(stage_root / "stage_1",
                    add_op.compile(mul_params).get_iq_files());

    const auto input_it = desc_.inputs.find("input");
    if (input_it == desc_.inputs.end()) {
        throw std::runtime_error("Add bank4 pass is missing input");
    }
    auto add_params = build_add_params_for_tile(0, total_words);
    // AddOp's phase-2 mapping uses RDATA1 for the temporary product and
    // RDATA2 for input.  para_alpha_bank==4 selects this fixed-route phase.
    add_params.para_alpha_bank = 4;
    add_params.para_alpha_addr = 0;
    add_params.para_other_bank = input_it->second.bank;
    add_params.para_other_addr = input_it->second.word_offset;
    add_params.para_other_broadcast = false;
    write_stage_iqs(stage_root / "stage_2",
                    add_op.compile(add_params).get_iq_files());

    write_stage_iqs(stage_root / "stage_3", generate_store_iq_files());
    return true;
}

bool AddLsuOp::assemble_full_case_resident(uint32_t micro_tiles) const {
    if (micro_tiles == 0) {
        throw std::runtime_error("resident Add case requires at least one micro tile");
    }

    // Reuse the base implementation for the complete smtools case skeleton:
    // data-list files, zeroed UR banks, output directories and meta_v3.json.
    // Its one-tile stages/HBM are deliberately replaced below by the resident
    // FPGA replay layout.
    if (!LsuOpBase::assemble_full_case_multistage()) return false;

    const auto input_it = desc_.inputs.find("input");
    const auto other_it = desc_.inputs.find("other");
    const auto alpha_it = desc_.inputs.find("alpha");
    if (input_it == desc_.inputs.end() || other_it == desc_.inputs.end() ||
        alpha_it == desc_.inputs.end()) {
        throw std::runtime_error("resident Add case is missing an input port");
    }
    const uint16_t input_words = input_it->second.word_count;
    const uint16_t other_words = other_it->second.word_count;
    const uint16_t output_words = desc_.output.word_count;
    if (input_words == 0 || other_words == 0 || output_words == 0) {
        throw std::runtime_error("resident Add case has an empty transfer");
    }

    // One SMC HBM image:
    //   [input tile 0..M-1 | other tile 0..M-1 | alpha (16 DMA words) |
    //    output tile 0..M-1].
    // This is intentionally the same dense resident arrangement used by the
    // passing LLaMA Mul cases; unlike the generic single-tile path, no 4KB
    // gaps are inserted between operands.
    const uint64_t input_base = 0;
    const uint64_t other_base = static_cast<uint64_t>(micro_tiles) * input_words * 16u;
    const uint64_t alpha_base = other_base +
        static_cast<uint64_t>(micro_tiles) * other_words * 16u;
    constexpr uint16_t alpha_dma_words = 16;
    const uint64_t output_base = alpha_base + static_cast<uint64_t>(alpha_dma_words) * 16u;

    const fs::path stage_root = fs::path(cfg_.case_root) / "smi_iq_inst";
    fs::remove_all(stage_root);

    // alpha is invariant for all tiles in an Add node.  Load it once and keep
    // bank2 resident throughout the pXX replay.
    std::vector<op::IqInstructionFile> alpha_load;
    append_bulk_load(alpha_load, alpha_it->second.bank, alpha_it->second.word_offset,
                     alpha_dma_words, alpha_base);
    uint32_t stage = 0;
    write_stage_iqs(stage_root / ("stage_" + std::to_string(stage++)), alpha_load);

    for (uint32_t tile = 0; tile < micro_tiles; ++tile) {
        std::vector<op::IqInstructionFile> loads;
        append_bulk_load(loads, input_it->second.bank, input_it->second.word_offset,
                         input_words,
                         input_base + static_cast<uint64_t>(tile) * input_words * 16u);
        append_bulk_load(loads, other_it->second.bank, other_it->second.word_offset,
                         other_words,
                         other_base + static_cast<uint64_t>(tile) * other_words * 16u);
        write_stage_iqs(stage_root / ("stage_" + std::to_string(stage++)), loads);

        if (compute_config_.use_fptofp_other) {
            const uint32_t source_words = compute_config_.fptofp_source_words != 0
                ? compute_config_.fptofp_source_words : other_words;
            const auto convert = generate_fptofp_other_iq_files(
                source_words, compute_config_.fptofp_source_bank,
                compute_config_.fptofp_temp_bank);
            write_stage_iqs(stage_root / ("stage_" + std::to_string(stage++)), convert);
        }

        op::AddOp add_op;
        // Scalar epsilon nodes are logically a [1147] vector distributed
        // across SMCs.  The FP32 Add IQ consumes one 128-bit vector per
        // issue in this shape; emitting a single W=144 command leaves the
        // trailing words untouched.  Keep each four-float word explicit.
        std::vector<op::IqInstructionFile> last_compute;
        if (!compute_config_.use_fptofp_other && compute_config_.other_broadcast) {
            for (uint16_t offset = 0; offset < output_words; ++offset) {
                auto compute = add_op.compile(build_add_params_for_tile(offset, 1)).get_iq_files();
                write_stage_iqs(stage_root / ("stage_" + std::to_string(stage++)), compute);
                last_compute = std::move(compute);
            }
        } else {
            last_compute = add_op.compile(
                build_add_params_for_tile(0, output_words)).get_iq_files();
            write_stage_iqs(stage_root / ("stage_" + std::to_string(stage++)), last_compute);
        }
        const auto wait = std::find_if(
            last_compute.begin(), last_compute.end(), [](const op::IqInstructionFile& file) {
                return file.para_iq_name == "ur-r0";
            });
        if (wait == last_compute.end()) {
            throw std::runtime_error("cannot build resident Add compute-to-store wait stage");
        }
        write_stage_iqs(stage_root / ("stage_" + std::to_string(stage++)), {*wait});

        std::vector<op::IqInstructionFile> stores;
        append_bulk_store(stores, desc_.output.bank, desc_.output.word_offset,
                          output_words,
                          output_base + static_cast<uint64_t>(tile) * output_words * 16u);
        write_stage_iqs(stage_root / ("stage_" + std::to_string(stage++)), stores);
    }
    return true;
}

void AddLsuOp::generate_golden_for_smc(
    uint8_t /*smc_id*/,
    const std::map<std::string, std::vector<uint8_t>>& input_datas,
    std::vector<uint8_t>& golden_out) const {

    const auto input_it = input_datas.find("input");
    const auto other_it = input_datas.find("other");
    const auto alpha_it = input_datas.find("alpha");
    if (input_it == input_datas.end() ||
        other_it == input_datas.end() ||
        alpha_it == input_datas.end() ||
        alpha_it->second.size() < 16) {
        golden_out.clear();
        return;
    }

    const auto& input = input_it->second;
    const auto other_storage = compute_config_.use_fptofp_other
        ? unpack_fptofp_other_to_fp32(other_it->second)
        : std::vector<uint8_t>{};
    const auto& other = compute_config_.use_fptofp_other ? other_storage : other_it->second;
    const auto& alpha = alpha_it->second;

    if (compute_config_.dtype == op::AddDataType::FP16 && compute_config_.w != 0) {
        constexpr uint32_t kFp16PerUrWord = 8;
        const uint32_t num_fp16 = compute_config_.other_broadcast
            ? static_cast<uint32_t>(input.size() / sizeof(uint16_t))
            : static_cast<uint32_t>(std::min(input.size(), other.size()) / sizeof(uint16_t));
        golden_out.resize(num_fp16 * sizeof(uint16_t));
        for (uint32_t i = 0; i < num_fp16; ++i) {
            uint16_t input_bits = 0;
            uint16_t other_bits = 0;
            uint16_t alpha_bits = 0;
            const uint32_t other_index = compute_config_.other_broadcast ? 0 : i;
            std::memcpy(&input_bits, input.data() + i * sizeof(uint16_t), sizeof(uint16_t));
            std::memcpy(&other_bits,
                        other.data() + other_index * sizeof(uint16_t),
                        sizeof(uint16_t));
            std::memcpy(&alpha_bits,
                        alpha.data() + (i % kFp16PerUrWord) * sizeof(uint16_t),
                        sizeof(uint16_t));
            const float result = app::float16_to_float32(input_bits) +
                                 app::float16_to_float32(alpha_bits) *
                                     app::float16_to_float32(other_bits);
            const uint16_t result_bits = app::float32_to_float16(result);
            std::memcpy(golden_out.data() + i * sizeof(uint16_t),
                        &result_bits,
                        sizeof(uint16_t));
        }
        return;
    }

    const uint32_t num_fp32 = compute_config_.other_broadcast
        ? static_cast<uint32_t>(input.size() / sizeof(float))
        : static_cast<uint32_t>(std::min(input.size(), other.size()) / sizeof(float));
    constexpr uint32_t kFp32PerUrWord = 4;
    golden_out.resize(num_fp32 * sizeof(float));
    for (uint32_t i = 0; i < num_fp32; ++i) {
        float input_value = 0.0f;
        float other_value = 0.0f;
        float alpha_value = 0.0f;
        const uint32_t other_index = compute_config_.other_broadcast ? 0 : i;
        std::memcpy(&input_value, input.data() + i * sizeof(float), sizeof(float));
        std::memcpy(&other_value, other.data() + other_index * sizeof(float), sizeof(float));
        std::memcpy(&alpha_value,
                    alpha.data() + (i % kFp32PerUrWord) * sizeof(float),
                    sizeof(float));

        volatile float scaled = alpha_value * other_value;
        const float result = input_value + scaled;
        std::memcpy(golden_out.data() + i * sizeof(float), &result, sizeof(float));
    }
}

} // namespace lsu
} // namespace aiacc
