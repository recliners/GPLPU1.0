#include "newton_method.h"
#include <cmath>
#include <stdexcept>

/**
 * @file newton_method.cpp
 * @brief 牛顿迭代法实现
 */

namespace aiacc {
namespace op {
namespace math {

/**
 * @brief 计算平方根 (x^0.5)
 * @param x 输入值 (x > 0)
 * @param max_iter 最大迭代次数
 * @return 平方根结果
 */
double newton_sqrt(double x, int max_iter) {
    if (x <= 0) {
        throw std::invalid_argument("Input must be positive for square root");
    }
    
    if (x == 1.0) {
        return 1.0;
    }
    
    // 改进初始猜测值
    double guess;
    if (x >= 1.0) {
        guess = x / 2.0;
    } else {
        guess = 1.0;
    }
    
    // 牛顿迭代
    for (int i = 0; i < max_iter; ++i) {
        guess = 0.5 * (guess + x / guess);
    }
    
    return guess;
}

/**
 * @brief 计算逆平方根 (x^-0.5)
 * @param x 输入值 (x > 0)
 * @param max_iter 最大迭代次数
 * @return 逆平方根结果
 */
double newton_rsqrt(double x, int max_iter) {
    if (x <= 0) {
        throw std::invalid_argument("Input must be positive for reciprocal square root");
    }
    
    if (x == 1.0) {
        return 1.0;
    }
    
    // 使用快速近似方法（基于用户提供的算法）
    float y = static_cast<float>(x);
    unsigned int i = *reinterpret_cast<unsigned int*>(&y);
    i = 0x5f3759df - (i >> 1);
    y = *reinterpret_cast<float*>(&i);
    
    // 确保结果为正数
    if (y < 0) {
        y = -y;
    }
    
    // 转换为double类型进行迭代
    double guess = static_cast<double>(y);
    
    // 牛顿迭代
    for (int i = 0; i < max_iter; ++i) {
        double half = 0.5;
        double threehalfs = 1.5;
        guess = guess * (threehalfs - (half * x * guess * guess));
    }
    
    return guess;
}

/**
 * @brief 计算任意次方根
 * @param x 输入值 (x > 0)
 * @param root 根指数 (root > 0)
 * @param max_iter 最大迭代次数
 * @return 方根结果
 */
double newton_root(double x, double root, int max_iter) {
    if (x <= 0) {
        throw std::invalid_argument("Input must be positive for root calculation");
    }
    
    if (root <= 0) {
        throw std::invalid_argument("Root exponent must be positive");
    }
    
    if (x == 1.0) {
        return 1.0;
    }
    
    // 改进初始猜测值
    double guess;
    if (x >= 1.0) {
        guess = std::exp(std::log(x) / root);
    } else {
        guess = 1.0;
    }
    
    // 牛顿迭代
    for (int i = 0; i < max_iter; ++i) {
        double guess_pow = std::pow(guess, root - 1.0);
        guess = ((root - 1.0) * guess + x / guess_pow) / root;
    }
    
    return guess;
}

} // namespace math
} // namespace op
} // namespace aiacc