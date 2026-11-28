#ifndef NEWTON_METHOD_H
#define NEWTON_METHOD_H

/**
 * @file newton_method.h
 * @brief 牛顿迭代法实现
 * 
 * 包含以下牛顿迭代法算法：
 * 1. 平方根计算 (x^0.5)
 * 2. 逆平方根计算 (x^-0.5)
 * 3. 任意次方根计算
 */

#include <cstdint>

namespace aiacc {
namespace op {
namespace math {

// ==========================================
// 牛顿迭代法
// ==========================================

/**
 * @brief 计算平方根 (x^0.5)
 * @param x 输入值 (x > 0)
 * @param max_iter 最大迭代次数
 * @return 平方根结果
 */
double newton_sqrt(double x, int max_iter = 4);

/**
 * @brief 计算逆平方根 (x^-0.5)
 * @param x 输入值 (x > 0)
 * @param max_iter 最大迭代次数
 * @return 逆平方根结果
 */
double newton_rsqrt(double x, int max_iter = 4);

/**
 * @brief 计算任意次方根
 * @param x 输入值 (x > 0)
 * @param root 根指数 (root > 0)
 * @param max_iter 最大迭代次数
 * @return 方根结果
 */
double newton_root(double x, double root, int max_iter = 6);

} // namespace math
} // namespace op
} // namespace aiacc

#endif // NEWTON_METHOD_H