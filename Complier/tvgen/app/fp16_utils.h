#ifndef FP16_UTILS_H
#define FP16_UTILS_H

/**
 * @file fp16_utils.h
 * @brief FP16 转换工具函数
 */

#include <cstdint>
#include <cstddef>
#include <vector>

namespace aiacc {
namespace app {

// ==========================================
// FP16 转换函数
// ==========================================

/**
 * @brief 将 float32 转换为 float16
 * @param f32 float32 值
 * @return float16 值（uint16_t）
 */
uint16_t float32_to_float16(float f32);

/**
 * @brief 将 float16 转换为 float32
 * @param f16 float16 值（uint16_t）
 * @return float32 值
 */
float float16_to_float32(uint16_t f16);

// ==========================================
// 位级读写（小端, vector<uint8_t> 缓冲）
// ==========================================
// 供 load_store_v3 各 LSU 算子的 HBM 铺放 / golden 生成共用。
inline void write_u16_le(std::vector<uint8_t>& out, size_t off, uint16_t v) {
    out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline uint16_t read_u16_le(const std::vector<uint8_t>& data, size_t off) {
    return static_cast<uint16_t>(data[off]) |
           static_cast<uint16_t>(static_cast<uint16_t>(data[off + 1]) << 8);
}

// ==========================================
// RTL FP16 乘法语义（非 IEEE）
// ==========================================
// FPMUL 对零/非规格化/最小规格化输入不走完整乘法管线, 直接输出
// (a ^ b) & 0x8000（带符号零）; 其余输入 f16→f32 精确乘 → f32→f16 舍入。
inline bool fp16_is_zero_denorm_or_min_norm(uint16_t bits) {
    const uint16_t exp = static_cast<uint16_t>((bits >> 10) & 0x1Fu);
    const uint16_t mant = static_cast<uint16_t>(bits & 0x03FFu);
    return exp == 0 || (exp == 1 && mant == 0);
}

inline uint16_t fp16_mul_like_rtl_non_ieee(uint16_t a_bits, uint16_t b_bits) {
    if (fp16_is_zero_denorm_or_min_norm(a_bits) ||
        fp16_is_zero_denorm_or_min_norm(b_bits)) {
        return static_cast<uint16_t>((a_bits ^ b_bits) & 0x8000u);
    }
    const float r = float16_to_float32(a_bits) * float16_to_float32(b_bits);
    return float32_to_float16(r);
}

} // namespace app
} // namespace aiacc

#endif // FP16_UTILS_H