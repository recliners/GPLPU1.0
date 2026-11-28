#include "taylor_series.h"
#include <cmath>
#include <stdexcept>

/**
 * @file taylor_series.cpp
 * @brief 泰勒级数展开实现
 */

namespace aiacc {
namespace op {
namespace math {

/**
 * @brief 计算指数函数 (e^x)
 * @param x 输入值
 * @param terms 展开项数
 * @return 指数函数结果
 */
double taylor_exp(double x, int terms) {
    // 处理大的正数情况
    if (x > 700) {
        throw std::overflow_error("Exponent too large");
    }
    
    // 处理大的负数情况
    if (x < -700) {
        return 0.0;
    }
    
    double result = 1.0;
    double term = 1.0;
    
    for (int i = 1; i < terms; ++i) {
        term *= x / i;
        result += term;
    }
    
    return result;
}

/**
 * @brief 计算自然对数 (ln(x))
 * @param x 输入值 (x > 0)
 * @param terms 展开项数
 * @return 自然对数结果
 */
double taylor_log(double x, int terms) {
    if (x <= 0) {
        throw std::invalid_argument("Input must be positive for natural logarithm");
    }
    
    // 使用 ln(x) = 2 * sum_{n=0}^∞ [(x-1)/(x+1)]^(2n+1)/(2n+1) 展开式
    // 适用于 x > 0
    
    if (x == 1.0) {
        return 0.0;
    }
    
    double y = (x - 1.0) / (x + 1.0);
    double y_sq = y * y;
    double term = y;
    double result = y;
    
    for (int n = 1; n < terms; ++n) {
        term *= y_sq;
        result += term / (2 * n + 1);
    }
    
    return 2.0 * result;
}

/**
 * @brief 计算一般幂函数 (x^y)
 * @param x 底数 (x > 0)
 * @param y 指数
 * @return 幂函数结果
 */
double taylor_pow(double x, double y) {
    if (x <= 0) {
        throw std::invalid_argument("Base must be positive for general power calculation");
    }
    
    // 特殊情况优化
    if (y == 0.0) {
        return 1.0;
    }
    
    if (y == 1.0) {
        return x;
    }
    
    if (y == 2.0) {
        return x * x;
    }
    
    if (y == -1.0) {
        return 1.0 / x;
    }
    
    // 整数指数优化
    if (std::abs(y - std::round(y)) < 1e-10) {
        int int_y = static_cast<int>(std::round(y));
        
        if (int_y > 0) {
            // 正整数指数
            double result = 1.0;
            for (int i = 0; i < int_y; ++i) {
                result *= x;
            }
            return result;
        } else {
            // 负整数指数
            double result = 1.0;
            for (int i = 0; i < -int_y; ++i) {
                result *= x;
            }
            return 1.0 / result;
        }
    }
    
    // 一般情况：使用对数转换
    // x^y = exp(y * ln(x))
    double log_x = taylor_log(x);
    double y_log_x = y * log_x;
    return taylor_exp(y_log_x);
}

} // namespace math
} // namespace op
} // namespace aiacc