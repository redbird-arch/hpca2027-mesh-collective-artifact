#pragma once

#include "types.hpp"
#include <vector>
#include <string>
#include <numeric>
#include <stdexcept>

namespace meshsim {

/**
 * Tensor data types with their bit widths
 */
enum class TensorType {
    INT8 = 8,
    INT16 = 16,
    INT32 = 32,
    INT64 = 64,
    UINT8 = 8,
    UINT16 = 16,
    UINT32 = 32,
    UINT64 = 64,
    FP16 = 16,
    BF16 = 16,
    FP32 = 32,
    FP64 = 64,
    TF32 = 19,      // TensorFloat-32 (19 bits effective)
    FP8_E4M3 = 8,   // FP8 with 4 exponent, 3 mantissa bits
    FP8_E5M2 = 8    // FP8 with 5 exponent, 2 mantissa bits
};

/**
 * Get the number of bits for a tensor type
 */
inline uint64_t getTensorTypeBits(TensorType type) {
    return static_cast<uint64_t>(type);
}

/**
 * Convert tensor type to string
 */
inline std::string tensorTypeToString(TensorType type) {
    switch (type) {
        case TensorType::INT8: return "INT8";
        case TensorType::INT16: return "INT16";
        case TensorType::INT32: return "INT32";
        case TensorType::INT64: return "INT64";
        case TensorType::UINT8: return "UINT8";
        case TensorType::UINT16: return "UINT16";
        case TensorType::UINT32: return "UINT32";
        case TensorType::UINT64: return "UINT64";
        case TensorType::FP16: return "FP16";
        case TensorType::BF16: return "BF16";
        case TensorType::FP32: return "FP32";
        case TensorType::FP64: return "FP64";
        case TensorType::TF32: return "TF32";
        case TensorType::FP8_E4M3: return "FP8_E4M3";
        case TensorType::FP8_E5M2: return "FP8_E5M2";
        default: return "UNKNOWN";
    }
}

/**
 * Tensor class - represents a multi-dimensional array with type information
 *
 * This class is designed for future use in tracking tensor data flow
 * through the simulation. Currently provides utility functions for
 * calculating tensor sizes in bits.
 *
 * Usage:
 *   Tensor t(0, TensorType::FP16, {32, 128, 128});  // batch=32, 128x128
 *   uint64_t bits = t.getBits();  // Total size in bits
 *   uint64_t elements = t.getNumElements();  // 32 * 128 * 128
 */
class Tensor {
public:
    /**
     * Construct a tensor with given properties
     * @param id Unique tensor identifier
     * @param type Data type (FP16, FP32, etc.)
     * @param shape Dimensions of the tensor
     */
    Tensor(TensorId id, TensorType type, std::vector<size_t> shape)
        : tensor_id_(id), tensor_type_(type), tensor_shape_(std::move(shape)) {
        computeBits();
    }

    /**
     * Construct a tensor with just size in bits (for simple cases)
     * @param id Unique tensor identifier
     * @param bits Total size in bits
     */
    Tensor(TensorId id, uint64_t bits)
        : tensor_id_(id), tensor_type_(TensorType::INT8),
          tensor_shape_(), tensor_bits_(bits) {}

    // Getters
    TensorId getId() const { return tensor_id_; }
    TensorType getType() const { return tensor_type_; }
    const std::vector<size_t>& getShape() const { return tensor_shape_; }
    uint64_t getBits() const { return tensor_bits_; }
    uint64_t getBytes() const { return (tensor_bits_ + 7) / 8; }

    /**
     * Get the number of elements in the tensor
     */
    size_t getNumElements() const {
        if (tensor_shape_.empty()) {
            return tensor_bits_ / getTensorTypeBits(tensor_type_);
        }
        return std::accumulate(tensor_shape_.begin(), tensor_shape_.end(),
                               size_t(1), std::multiplies<size_t>());
    }

    /**
     * Get the number of dimensions
     */
    size_t getRank() const { return tensor_shape_.size(); }

    /**
     * Get a specific dimension size
     */
    size_t getDim(size_t idx) const {
        if (idx >= tensor_shape_.size()) {
            throw std::out_of_range("Dimension index out of range");
        }
        return tensor_shape_[idx];
    }

    // Setters (builder pattern)
    Tensor& setId(TensorId id) { tensor_id_ = id; return *this; }

    Tensor& setType(TensorType type) {
        tensor_type_ = type;
        computeBits();
        return *this;
    }

    Tensor& setShape(std::vector<size_t> shape) {
        tensor_shape_ = std::move(shape);
        computeBits();
        return *this;
    }

    /**
     * Get string representation
     */
    std::string toString() const {
        std::string result = "Tensor(id=" + std::to_string(tensor_id_);
        result += ", type=" + tensorTypeToString(tensor_type_);
        result += ", shape=[";
        for (size_t i = 0; i < tensor_shape_.size(); ++i) {
            if (i > 0) result += ", ";
            result += std::to_string(tensor_shape_[i]);
        }
        result += "], bits=" + std::to_string(tensor_bits_) + ")";
        return result;
    }

    // Static factory methods for common tensor sizes

    /**
     * Create a tensor from size in bytes
     */
    static Tensor fromBytes(TensorId id, uint64_t bytes) {
        return Tensor(id, bytes * 8);
    }

    /**
     * Create a tensor from size in KB
     */
    static Tensor fromKB(TensorId id, double kb) {
        return Tensor(id, static_cast<uint64_t>(kb * 1024 * 8));
    }

    /**
     * Create a tensor from size in MB
     */
    static Tensor fromMB(TensorId id, double mb) {
        return Tensor(id, static_cast<uint64_t>(mb * 1024 * 1024 * 8));
    }

    /**
     * Create a tensor from size in GB
     */
    static Tensor fromGB(TensorId id, double gb) {
        return Tensor(id, static_cast<uint64_t>(gb * 1024 * 1024 * 1024 * 8));
    }

private:
    TensorId tensor_id_;
    TensorType tensor_type_;
    std::vector<size_t> tensor_shape_;
    uint64_t tensor_bits_ = 0;

    void computeBits() {
        if (tensor_shape_.empty()) {
            return;  // Keep existing tensor_bits_
        }
        size_t num_elements = getNumElements();
        tensor_bits_ = num_elements * getTensorTypeBits(tensor_type_);
    }
};

} // namespace meshsim
