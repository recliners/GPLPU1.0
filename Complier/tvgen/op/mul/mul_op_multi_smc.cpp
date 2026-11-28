#include "mul_op.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstdint>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

namespace aiacc { namespace op { namespace multi_smc_mul {

static uint32_t epw(MulDataType t) { return t == MulDataType::FP16 ? 8u : 4u; }
static uint32_t bpe(MulDataType t) { return t == MulDataType::FP16 ? 2u : 4u; }
static const char* dtype_name(MulDataType t) { return t == MulDataType::FP16 ? "fp16" : "fp32"; }

struct SmcIqBundle { uint8_t smc_id{0}; MulOpParams params{}; std::vector<IqInstructionFile> iq_files; };
struct UrBundle { std::array<std::vector<uint8_t>, 8> banks{}; };
struct CompileOptions {
    MulOpParams base_params{};
    uint32_t seed{1};
    uint32_t smc_num{8};
    std::vector<uint32_t> split_w{};
};
struct CompileResult {
    std::vector<SmcIqBundle> smcs{};
    std::vector<UrBundle> urs{};
    std::vector<std::vector<uint8_t>> golden_slices{};
    app::AppOperatorRequest req{};
    std::vector<uint8_t> input_bin, other_bin, golden_bin;
};

static constexpr uint32_t kBankWordBytes = 16;
static constexpr uint32_t kBankDepthWords = 256;

static std::vector<uint32_t> make_even_split(uint32_t total_w, uint32_t smc_num) {
    if (smc_num == 0) throw std::invalid_argument("smc_num must be non-zero");
    if (total_w % smc_num != 0) throw std::invalid_argument("W must divide smc_num for even split");
    return std::vector<uint32_t>(smc_num, total_w / smc_num);
}

static void validate(const MulOpParams& p, const std::vector<uint32_t>& split) {
    if (p.para_n != 1 || p.para_c != 1 || p.para_h != 1) throw std::invalid_argument("multi-SMC mul expects N=C=H=1");
    if (split.empty()) throw std::invalid_argument("split is empty");
    if (split.size() > 32) throw std::invalid_argument("SMC count exceeds 32");
    uint32_t sum = 0, e = epw(p.para_dtype);
    for (uint32_t w : split) {
        if (w == 0) throw std::invalid_argument("split widths must be non-zero");
        if ((w % e) != 0) throw std::invalid_argument("each split width must align to elems_per_word");
        sum += w;
    }
    if (sum != p.para_w) throw std::invalid_argument("split widths must sum to W");
}

static std::vector<uint8_t> slice(const std::vector<uint8_t>& v, uint32_t elem0, uint32_t elems, MulDataType t) {
    uint32_t s = elem0 * bpe(t), n = elems * bpe(t);
    if (s + n > v.size()) throw std::runtime_error("slice exceeds data size");
    return std::vector<uint8_t>(v.begin() + s, v.begin() + s + n);
}
static std::vector<uint8_t> zeros(uint32_t elems, MulDataType t) { return std::vector<uint8_t>(elems * bpe(t), 0); }

static std::vector<uint8_t> make_bank_image(const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> image(kBankDepthWords * kBankWordBytes, 0);
    const size_t n = std::min(image.size(), payload.size());
    std::copy(payload.begin(), payload.begin() + n, image.begin());
    return image;
}

static app::AppOperatorRequest make_tvgen_req(const CompileOptions& opt) {
    app::AppOperatorRequest req;
    req.para_operator = "Mul";
    req.para_dimensions.para_n = opt.base_params.para_n;
    req.para_dimensions.para_c = opt.base_params.para_c;
    req.para_dimensions.para_h = opt.base_params.para_h;
    req.para_dimensions.para_w = opt.base_params.para_w;
    req.para_layout_mode = "default";
    std::mt19937 rng(opt.seed);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    MulOp mul;
    mul.fill_random_request(req, rng, dist, dtype_name(opt.base_params.para_dtype));
    return req;
}

CompileResult compile_multi_local_mul(const CompileOptions& opt) {
    std::vector<uint32_t> split = opt.split_w.empty() ? make_even_split(opt.base_params.para_w, opt.smc_num) : opt.split_w;
    validate(opt.base_params, split);
    MulOp mul;
    CompileResult r;
    r.req = make_tvgen_req(opt);
    std::vector<uint8_t> alpha_dummy;  // mul has no alpha
    if (!mul.generate_data(r.req, r.input_bin, r.other_bin, alpha_dummy)) throw std::runtime_error("MulOp::generate_data failed");
    if (!mul.calculate_golden(r.req, r.golden_bin)) throw std::runtime_error("MulOp::calculate_golden failed");
    uint32_t off = 0;
    for (uint32_t i = 0; i < split.size(); ++i) {
        MulOpParams p = opt.base_params;
        p.para_w = split[i];
        // Allocate non-overlapping UR addresses for this SMC's local data
        // Since each SMC has its own local UR, all can start at addr 0
        p.para_input_addr  = 0;
        p.para_other_addr  = 0;
        p.para_output_addr = 0;
        // multi-SMC 链路补偿：rtovr-3/4 读路由统一补长 (num_smc-1)
        if (opt.smc_num > 1) {
            p.para_rtovr_read_extend_loops =
                static_cast<uint16_t>(std::min<uint32_t>(opt.smc_num - 1, 1023u));
        }
        MulOpInstructions inst = mul.compile(p);
        r.smcs.push_back({static_cast<uint8_t>(i), p, inst.get_iq_files()});
        UrBundle u;
        u.banks[0] = make_bank_image(slice(r.input_bin, off, split[i], opt.base_params.para_dtype));
        u.banks[1] = make_bank_image(slice(r.other_bin, off, split[i], opt.base_params.para_dtype));
        u.banks[2] = make_bank_image({});
        u.banks[3] = make_bank_image({});
        u.banks[4] = make_bank_image({});
        u.banks[5] = make_bank_image({});
        u.banks[6] = make_bank_image({});
        u.banks[7] = make_bank_image({});
        r.urs.push_back(std::move(u));
        r.golden_slices.push_back(slice(r.golden_bin, off, split[i], opt.base_params.para_dtype));
        off += split[i];
    }
    return r;
}

} } }

#ifdef MUL_MULTI_SMC_STANDALONE
namespace {
using namespace aiacc::op;
using aiacc::op::multi_smc_mul::CompileOptions;
using aiacc::op::multi_smc_mul::CompileResult;
using aiacc::op::multi_smc_mul::SmcIqBundle;
using aiacc::op::multi_smc_mul::UrBundle;
using aiacc::op::multi_smc_mul::compile_multi_local_mul;

static std::string lower(std::string s) { std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c){ return (char)std::tolower(c); }); return s; }
static MulDataType parse_dtype(const std::string& s) { auto d = lower(s); if (d == "fp16" || d == "float16") return MulDataType::FP16; if (d == "fp32" || d == "float32") return MulDataType::FP32; throw std::invalid_argument("bad dtype: " + s); }
static const char* dname(MulDataType t) { return t == MulDataType::FP16 ? "fp16" : "fp32"; }
static uint32_t se_pw(MulDataType t) { return t == MulDataType::FP16 ? 8u : 4u; }
static std::string jp(const std::string& a, const std::string& b) { return a.empty() ? b : (a.back() == '/' ? a + b : a + "/" + b); }
static void mkdirs(const std::string& p) { std::string cur; for (char c: p) { cur += c; if (c == '/' && cur.size() > 1 && mkdir(cur.c_str(),0755) && errno != EEXIST) throw std::runtime_error("mkdir failed: "+cur); } if (!p.empty() && mkdir(p.c_str(),0755) && errno != EEXIST) throw std::runtime_error("mkdir failed: "+p); }
static void bin(const std::string& p, const std::vector<uint8_t>& d) { std::ofstream o(p, std::ios::binary); if(!o) throw std::runtime_error("open failed: "+p); o.write((const char*)d.data(), (std::streamsize)d.size()); }
static void hexrows(const std::string& p, const std::vector<uint8_t>& d, uint32_t row) { if(row == 0 || d.size()%row) throw std::runtime_error("unaligned hex rows: "+p); std::ofstream o(p); if(!o) throw std::runtime_error("open failed: "+p); o<<std::hex<<std::setfill('0'); for(uint32_t off=0; off<d.size(); off+=row){ for(uint32_t i=0;i<row;++i) o<<std::setw(2)<<(uint32_t)d[off+i]; o<<'\n'; } }
static void write_hex_instructions(const std::string& dir, const SmcIqBundle& b) {
    std::string inst_dir = jp(dir, "hex_instructions");
    mkdirs(inst_dir);
    for (const auto& f : b.iq_files) {
        const std::string path = jp(inst_dir, f.get_filename_no_ext() + ".hex");
        uint32_t row = (f.para_width_bits + 7u) / 8u;
        std::cerr << "[DEBUG] " << f.get_filename_no_ext() << " size=" << f.para_data.size() << " row=" << row << " width_bits=" << f.para_width_bits << "\n";
        hexrows(path, f.para_data, (f.para_width_bits + 7u) / 8u);
    }
}
static void write_ur_raw(const std::string& dir, const UrBundle& u) {
    mkdirs(dir);
    for (uint32_t i = 0; i < u.banks.size(); ++i) {
        const std::string path = jp(dir, "ur_" + (i < 10 ? std::string("0") : std::string("")) + std::to_string(i) + ".hex");
        hexrows(path, u.banks[i], 16);
    }
}
static void write_simulator_config(const std::string& dir) {
    std::ofstream o(jp(dir, "simulator_config.json"));
    if(!o) throw std::runtime_error("open failed: simulator_config.json");
    o << "{\n"
      << "  \"operator\": \"Mul\",\n"
      << "  \"settings\": {\n"
      << "    \"output_banks\": [3],\n"
      << "    \"output_start_addr\": 0\n"
      << "  }\n"
      << "}\n";
}
static void write_tvgen_case(const std::string& raw_dir, const SmcIqBundle& b, const UrBundle& u, const std::vector<uint8_t>& golden) {
    mkdirs(raw_dir);
    write_hex_instructions(raw_dir, b);
    write_ur_raw(raw_dir, u);
    bin(jp(raw_dir, "golden.bin"), golden);
    write_simulator_config(raw_dir);
}
static void prepare_rtl_case(const std::string& raw_dir, const std::string& sim_dir, const std::string& test_name) {
    const std::string script = "/home/sunny/Jianyuan/aiacc/SMI_IQ/scripts/prepare_rtl_test.py";
    std::string cmd = "python3 '" + script + "' --tvgen-dir '" + raw_dir + "' --test-name '" + test_name + "' --sim-dir '" + sim_dir + "'";
    int rc = std::system(cmd.c_str());
    if (rc != 0) throw std::runtime_error("prepare_rtl_test.py failed for " + test_name);
}
static void write_output_bank(const std::string& sim_case_dir,
                              const std::vector<uint8_t>& golden_slice,
                              uint32_t output_bank) {
    std::string out_dir = jp(sim_case_dir, "output_bank");
    mkdirs(out_dir);
    std::vector<uint8_t> zero(256 * 16, 0);
    std::vector<uint8_t> golden_image = make_bank_image(golden_slice);
    for (uint32_t i = 0; i < 8; ++i) {
        const std::vector<uint8_t>& src = (i == output_bank) ? golden_image : zero;
        hexrows(jp(out_dir, "bank" + std::to_string(i) + "_final.hex"), src, 16);
    }
}

static std::vector<uint32_t> parse_split(std::string s) {
    std::replace(s.begin(), s.end(), '-', ',');
    std::vector<uint32_t> out; size_t pos = 0;
    while (pos < s.size()) { size_t comma = s.find(',', pos); std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos); if(tok.empty()) throw std::invalid_argument("empty split item"); out.push_back((uint32_t)std::stoul(tok)); if(comma == std::string::npos) break; pos = comma + 1; }
    return out;
}

static CompileOptions args(int argc, char** argv, std::string& out, std::string& sim_dir) {
    CompileOptions o; o.base_params.para_n=1; o.base_params.para_c=1; o.base_params.para_h=1; o.base_params.para_w=32; o.base_params.para_dtype=MulDataType::FP32; out="out/multi_smc_mul"; sim_dir="/home/jabari/Jianyuan_rtl_ceshi_copy_clannad";
    for(int i=1;i<argc;++i){ std::string a=argv[i]; auto val=[&](){ if(i+1>=argc) throw std::invalid_argument("missing value for "+a); return std::string(argv[++i]); };
        if(a=="--help"||a=="-h"){ std::cout<<"Usage: "<<argv[0]<<" [--dtype fp32|fp16] [--w W] [--smc-num N] [--split A,B,...] [--seed S] [--output DIR] [--sim-dir DIR]\n"; std::exit(0); }
        else if(a=="--dtype") o.base_params.para_dtype=parse_dtype(val()); else if(a=="--w") o.base_params.para_w=(uint32_t)std::stoul(val()); else if(a=="--smc-num") o.smc_num=(uint32_t)std::stoul(val()); else if(a=="--split") o.split_w=parse_split(val()); else if(a=="--seed") o.seed=(uint32_t)std::stoul(val()); else if(a=="--output") out=val(); else if(a=="--sim-dir") sim_dir=val(); else throw std::invalid_argument("unknown arg: "+a);
    }
    if (!o.split_w.empty()) o.smc_num = (uint32_t)o.split_w.size();
    return o;
}
}

int main(int argc, char** argv) {
    try {
        std::string out, sim_dir; auto opt = args(argc, argv, out, sim_dir); auto r = compile_multi_local_mul(opt); mkdirs(out);
        const std::string raw_root = jp(out, "tvgen");
        for(size_t i=0;i<r.smcs.size();++i){
            const std::string raw_case = jp(raw_root, "smc_" + std::to_string(i));
            write_tvgen_case(raw_case, r.smcs[i], r.urs[i], r.golden_slices[i]);
            const std::string case_parent = "operators/binary/math/mul/acb_bundle";
            const std::string test_name = case_parent + "/smc_" + std::to_string(i);
            prepare_rtl_case(raw_case, sim_dir, test_name);
            const std::string case_dir = jp(sim_dir, "test_atomic_ops/" + case_parent + "/smc_" + std::to_string(i));
            write_output_bank(case_dir, r.golden_slices[i], r.smcs[i].params.para_output_bank);
        }
        std::cout << "[OK] Multi-SMC local Mul prepared under " << sim_dir << "/test_atomic_ops/operators/binary/math/mul/acb_bundle/\n"
                  << "     SMC count: " << r.smcs.size() << "\n"
                  << "     TVGen raw output: " << raw_root << "\n";
        return 0;
    } catch(const std::exception& e) { std::cerr << "[ERROR] " << e.what() << "\n"; return 1; }
}
#endif
