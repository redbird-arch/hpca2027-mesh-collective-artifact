#ifndef __LIBUTIL_MATH_UTIL_H__
#define __LIBUTIL_MATH_UTIL_H__

#include <cmath>

namespace LibUtil
{
    class Math
    {
        public:
            static const double epsilon;

            static inline bool isEqual(double value1_, double value2_)
            {
                return (std::fabs(value1_ - value2_) < epsilon);
            }
    };
} // namespace LibUtil

#endif // __LIBUTIL_MATH_UTIL_H__

