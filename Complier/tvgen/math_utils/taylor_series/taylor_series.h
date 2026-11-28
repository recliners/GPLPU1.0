#ifndef TAYLOR_SERIES_H
#define TAYLOR_SERIES_H

/**
 * @file taylor_series.h
 * @brief 泰勒级数展开实现
 * 
 * 包含以下泰勒级数展开算法：
 * 1. 指数函数 (e^x)
 * 2. 自然对数 (ln(x))
 * 3. 一般幂函数 (x^y)
 */

#include <cstdint>

namespace aiacc {
namespace op {
namespace math {

// ==========================================
// 泰勒级数展开
// ==========================================

/**
 * @brief 计算指数函数 (e^x)
 * @param x 输入值
 * @param terms 展开项数
 * @return 指数函数结果
 */
double taylor_exp(double x, int terms = 10);

/**
 * @brief 计算自然对数 (ln(x))
 * @param x 输入值 (x > 0)
 * @param terms 展开项数
 * @return 自然对数结果
 */
double taylor_log(double x, int terms = 10);

/**
 * @brief 计算一般幂函数 (x^y)
 * @param x 底数 (x > 0)
 * @param y 指数
 * @return 幂函数结果
 */
double taylor_pow(double x, double y);

} // namespace math
} // namespace op
} // namespace aiacc

#endif // TAYLOR_SERIES_H