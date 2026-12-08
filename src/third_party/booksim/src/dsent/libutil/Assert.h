#ifndef __LIBUTIL_ASSERT_H__
#define __LIBUTIL_ASSERT_H__

#include "LibString.h"
#include "Exception.h"

#ifdef NDEBUG
#define ASSERT(test_value_,exception_msg_)
#else
#define ASSERT(test_value_,msg_) \
    do \
    { \
        if(!(test_value_)) \
        { \
            const LibUtil::String& exception_msg = LibUtil::String::format("\nAt %s:%d\n", __FILE__, __LINE__) + (String)(msg_); \
            throw LibUtil::Exception(exception_msg); \
        } \
    } while(0);
#endif

#endif // __LIBUTIL_ASSERT_H__

