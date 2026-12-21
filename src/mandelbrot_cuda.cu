#include "mandelbrot_render.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mandelbrot {
namespace {

struct DoubleParams {
    double left = 0.0;
    double top = 0.0;
    double pixel_width = 1.0;
    double pixel_height = 1.0;
    int width = 0;
    int height = 0;
    int max_iterations = 256;
};

struct FloatParams {
    float left = 0.0f;
    float top = 0.0f;
    float pixel_width = 1.0f;
    float pixel_height = 1.0f;
    int width = 0;
    int height = 0;
    int max_iterations = 256;
};

__device__ float smooth_escape_value(double radius_squared, int iteration) {
    if (isfinite(radius_squared) && radius_squared > 0.0) {
        const double log_abs = 0.5 * log(radius_squared);
        const double smooth =
            static_cast<double>(iteration) + 1.0 - log2(log_abs);
        if (isfinite(smooth)) {
            return static_cast<float>(fmax(0.5, smooth));
        }
    }
    return static_cast<float>(iteration);
}

__device__ float escape_value_double(double c_re, double c_im,
                                     int max_iterations) {
    double z_re = 0.0;
    double z_im = 0.0;
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const double next_re = z_re * z_re - z_im * z_im + c_re;
        const double next_im = 2.0 * z_re * z_im + c_im;
        z_re = next_re;
        z_im = next_im;

        const double radius_squared = z_re * z_re + z_im * z_im;
        if (!(radius_squared <= 4.0)) {
            return smooth_escape_value(radius_squared, iteration);
        }
    }
    return 0.0f;
}

__device__ float escape_value_float(float c_re, float c_im,
                                    int max_iterations) {
    float z_re = 0.0f;
    float z_im = 0.0f;
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const float next_re = z_re * z_re - z_im * z_im + c_re;
        const float next_im = 2.0f * z_re * z_im + c_im;
        z_re = next_re;
        z_im = next_im;

        const float radius_squared = z_re * z_re + z_im * z_im;
        if (!(radius_squared <= 4.0f)) {
            return smooth_escape_value(
                static_cast<double>(radius_squared), iteration);
        }
    }
    return 0.0f;
}

// ---------------------------------------------------------------------------
// Fixed-point arbitrary-precision arithmetic for the CUDA backends.
//
// A value is a signed two's-complement integer with `Bits` bits, of which
// kFixedIntegerBits are integer bits (including the sign) and the rest are
// fractional.  That gives the range [-2^(kFixedIntegerBits-1),
// 2^(kFixedIntegerBits-1)) with 2^-(Bits-kFixedIntegerBits) resolution.
// ---------------------------------------------------------------------------

template <int Bits>
struct FixedNumber {
    static constexpr int kLimbs = Bits / 32;
    static constexpr int kFractionalBits = Bits - kFixedIntegerBits;
    std::uint32_t limb[kLimbs];
};

template <int Bits>
__device__ bool fixed_is_negative(const FixedNumber<Bits>& value) {
    return (value.limb[FixedNumber<Bits>::kLimbs - 1] >> 31) != 0u;
}

template <int Bits>
__device__ FixedNumber<Bits> fixed_negate(const FixedNumber<Bits>& value) {
    FixedNumber<Bits> result;
    std::uint64_t carry = 1;
    for (int i = 0; i < FixedNumber<Bits>::kLimbs; ++i) {
        const std::uint64_t sum =
            static_cast<std::uint64_t>(~value.limb[i]) + carry;
        result.limb[i] = static_cast<std::uint32_t>(sum);
        carry = sum >> 32;
    }
    return result;
}

template <int Bits>
__device__ FixedNumber<Bits> fixed_add(const FixedNumber<Bits>& a,
                                       const FixedNumber<Bits>& b) {
    FixedNumber<Bits> result;
    std::uint64_t carry = 0;
    for (int i = 0; i < FixedNumber<Bits>::kLimbs; ++i) {
        const std::uint64_t sum =
            static_cast<std::uint64_t>(a.limb[i]) + b.limb[i] + carry;
        result.limb[i] = static_cast<std::uint32_t>(sum);
        carry = sum >> 32;
    }
    return result;
}

template <int Bits>
__device__ FixedNumber<Bits> fixed_subtract(const FixedNumber<Bits>& a,
                                            const FixedNumber<Bits>& b) {
    return fixed_add(a, fixed_negate(b));
}

template <int Bits>
__device__ FixedNumber<Bits> fixed_multiply_unsigned(
    const FixedNumber<Bits>& a, std::uint32_t multiplier) {
    FixedNumber<Bits> result;
    std::uint64_t carry = 0;
    for (int i = 0; i < FixedNumber<Bits>::kLimbs; ++i) {
        const std::uint64_t product =
            static_cast<std::uint64_t>(a.limb[i]) * multiplier + carry;
        result.limb[i] = static_cast<std::uint32_t>(product);
        carry = product >> 32;
    }
    return result;
}

template <int Bits>
__device__ FixedNumber<Bits> fixed_half_positive(
    const FixedNumber<Bits>& value) {
    FixedNumber<Bits> result;
    const int limbs = FixedNumber<Bits>::kLimbs;
    for (int i = 0; i < limbs; ++i) {
        const std::uint32_t high =
            (i + 1 < limbs) ? ((value.limb[i + 1] & 1u) << 31) : 0u;
        result.limb[i] = (value.limb[i] >> 1) | high;
    }
    return result;
}

template <int Bits>
__device__ FixedNumber<Bits> fixed_load(const std::uint32_t* source) {
    FixedNumber<Bits> result;
    for (int i = 0; i < FixedNumber<Bits>::kLimbs; ++i) {
        result.limb[i] = source[i];
    }
    return result;
}

template <int Bits>
__device__ FixedNumber<Bits> fixed_multiply(const FixedNumber<Bits>& a,
                                            const FixedNumber<Bits>& b) {
    constexpr int kLimbs = FixedNumber<Bits>::kLimbs;
    constexpr int kFractionalBits = FixedNumber<Bits>::kFractionalBits;

    const bool negative = fixed_is_negative(a) != fixed_is_negative(b);
    const FixedNumber<Bits> positive_a =
        fixed_is_negative(a) ? fixed_negate(a) : a;
    const FixedNumber<Bits> positive_b =
        fixed_is_negative(b) ? fixed_negate(b) : b;

    std::uint32_t product[2 * kLimbs] = {};
    for (int i = 0; i < kLimbs; ++i) {
        std::uint64_t carry = 0;
        for (int j = 0; j < kLimbs; ++j) {
            const std::uint64_t partial =
                static_cast<std::uint64_t>(positive_a.limb[i]) *
                    positive_b.limb[j] +
                product[i + j] + carry;
            product[i + j] = static_cast<std::uint32_t>(partial);
            carry = partial >> 32;
        }
        product[i + kLimbs] += static_cast<std::uint32_t>(carry);
    }

    constexpr int kWordShift = kFractionalBits / 32;
    constexpr int kBitShift = kFractionalBits % 32;
    FixedNumber<Bits> result;
    for (int i = 0; i < kLimbs; ++i) {
        const int source = i + kWordShift;
        std::uint32_t low = product[source] >> kBitShift;
        std::uint32_t high = 0;
        if (kBitShift != 0 && source + 1 < 2 * kLimbs) {
            high = product[source + 1] << (32 - kBitShift);
        }
        result.limb[i] = low | high;
    }
    return negative ? fixed_negate(result) : result;
}

template <int Bits>
__device__ bool fixed_exceeds_four(const FixedNumber<Bits>& value) {
    if (fixed_is_negative(value)) {
        return false;
    }
    constexpr int kBits = FixedNumber<Bits>::kFractionalBits + 2;
    constexpr int kLimb = kBits / 32;
    constexpr int kOffset = kBits % 32;
    constexpr int kLimbs = FixedNumber<Bits>::kLimbs;

    for (int i = kLimbs - 1; i > kLimb; --i) {
        if (value.limb[i] != 0u) {
            return true;
        }
    }
    const std::uint32_t threshold_bit = 1u << kOffset;
    const std::uint32_t high_mask = ~(threshold_bit - 1u);
    const std::uint32_t high = value.limb[kLimb] & high_mask;
    if (high > threshold_bit) {
        return true;
    }
    if (high < threshold_bit) {
        return false;
    }
    if (kOffset > 0 && (value.limb[kLimb] & (threshold_bit - 1u)) != 0u) {
        return true;
    }
    for (int i = kLimb - 1; i >= 0; --i) {
        if (value.limb[i] != 0u) {
            return true;
        }
    }
    return false;
}

template <int Bits>
__device__ double fixed_to_double_nonnegative(
    const FixedNumber<Bits>& value) {
    constexpr int kLimbs = FixedNumber<Bits>::kLimbs;
    int top = kLimbs - 1;
    while (top >= 0 && value.limb[top] == 0u) {
        --top;
    }
    if (top < 0) {
        return 0.0;
    }
    int low = top - 3;
    if (low < 0) {
        low = 0;
    }
    double mantissa = 0.0;
    for (int i = top; i >= low; --i) {
        mantissa = mantissa * 4294967296.0 +
                   static_cast<double>(value.limb[i]);
    }
    return ldexp(mantissa,
                 32 * low - FixedNumber<Bits>::kFractionalBits);
}

__global__ void escape_kernel_double(const DoubleParams params,
                                     float* values) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = params.width * params.height;
    if (pixel >= total) {
        return;
    }
    const int x = pixel % params.width;
    const int y = pixel / params.width;
    const double c_re =
        params.left + (static_cast<double>(x) + 0.5) * params.pixel_width;
    const double c_im =
        params.top - (static_cast<double>(y) + 0.5) * params.pixel_height;
    values[pixel] =
        escape_value_double(c_re, c_im, params.max_iterations);
}

__global__ void escape_kernel_float(const FloatParams params, float* values) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = params.width * params.height;
    if (pixel >= total) {
        return;
    }
    const int x = pixel % params.width;
    const int y = pixel / params.width;
    const float c_re =
        params.left + (static_cast<float>(x) + 0.5f) * params.pixel_width;
    const float c_im =
        params.top - (static_cast<float>(y) + 0.5f) * params.pixel_height;
    values[pixel] = escape_value_float(c_re, c_im, params.max_iterations);
}

template <int Bits>
__global__ void escape_kernel_fixed(const FixedPointRect rect, int width,
                                    int height, int max_iterations,
                                    float* values) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = width * height;
    if (pixel >= total) {
        return;
    }
    const int x = pixel % width;
    const int y = pixel / width;

    const FixedNumber<Bits> left = fixed_load<Bits>(rect.left);
    const FixedNumber<Bits> top = fixed_load<Bits>(rect.top);
    const FixedNumber<Bits> pixel_width =
        fixed_load<Bits>(rect.pixel_width);
    const FixedNumber<Bits> pixel_height =
        fixed_load<Bits>(rect.pixel_height);
    const FixedNumber<Bits> half_pixel_width =
        fixed_half_positive(pixel_width);
    const FixedNumber<Bits> half_pixel_height =
        fixed_half_positive(pixel_height);

    const FixedNumber<Bits> c_re = fixed_add(
        fixed_add(left, fixed_multiply_unsigned(pixel_width,
                                                static_cast<std::uint32_t>(x))),
        half_pixel_width);
    const FixedNumber<Bits> c_im = fixed_subtract(
        fixed_subtract(top, fixed_multiply_unsigned(
                                pixel_height,
                                static_cast<std::uint32_t>(y))),
        half_pixel_height);

    FixedNumber<Bits> z_re = {};
    FixedNumber<Bits> z_im = {};
    FixedNumber<Bits> re_squared = {};
    FixedNumber<Bits> im_squared = {};

    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        // The cached squares hold z_re^2 and z_im^2 for the current z, so
        // each iteration needs three big multiplications: the cross term and
        // the two squares of the new z used for the radius check.
        const FixedNumber<Bits> next_re = fixed_add(
            fixed_subtract(re_squared, im_squared), c_re);
        const FixedNumber<Bits> cross = fixed_multiply(z_re, z_im);
        const FixedNumber<Bits> next_im = fixed_add(
            fixed_add(cross, cross), c_im);
        z_re = next_re;
        z_im = next_im;
        re_squared = fixed_multiply(z_re, z_re);
        im_squared = fixed_multiply(z_im, z_im);
        const FixedNumber<Bits> radius_squared =
            fixed_add(re_squared, im_squared);
        if (fixed_exceeds_four(radius_squared)) {
            values[pixel] = smooth_escape_value(
                fixed_to_double_nonnegative(radius_squared), iteration);
            return;
        }
    }
    values[pixel] = 0.0f;
}

void release_device_memory(float*& device_values) {
    if (device_values != nullptr) {
        cudaFree(device_values);
        device_values = nullptr;
    }
    cudaGetLastError();
}

bool fail_cuda(float*& device_values, std::string& error,
               cudaError_t failure) {
    if (failure != cudaSuccess) {
        error = cudaGetErrorString(failure);
    }
    release_device_memory(device_values);
    return false;
}

bool launch_native(const RenderRequest& request, float* device_values,
                   std::string& error) {
    const int threads = 256;
    const std::size_t pixel_count =
        static_cast<std::size_t>(request.width) *
        static_cast<std::size_t>(request.height);
    const int blocks = static_cast<int>(
        (pixel_count + static_cast<std::size_t>(threads) - 1) /
        static_cast<std::size_t>(threads));
    if (request.precision == Precision::Float) {
        FloatParams params;
        params.left = static_cast<float>(request.left);
        params.top = static_cast<float>(request.top);
        params.pixel_width = static_cast<float>(request.pixel_width);
        params.pixel_height = static_cast<float>(request.pixel_height);
        params.width = request.width;
        params.height = request.height;
        params.max_iterations = request.max_iterations;
        escape_kernel_float<<<blocks, threads>>>(params, device_values);
    } else {
        DoubleParams params;
        params.left = request.left;
        params.top = request.top;
        params.pixel_width = request.pixel_width;
        params.pixel_height = request.pixel_height;
        params.width = request.width;
        params.height = request.height;
        params.max_iterations = request.max_iterations;
        escape_kernel_double<<<blocks, threads>>>(params, device_values);
    }
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) {
        status = cudaDeviceSynchronize();
    }
    if (status != cudaSuccess) {
        error = cudaGetErrorString(status);
        release_device_memory(device_values);
        return false;
    }
    return true;
}

template <int Bits>
bool launch_fixed(const RenderRequest& request,
                  const FixedPointRect& rect, float* device_values,
                  std::string& error) {
    const int threads = 256;
    const std::size_t pixel_count =
        static_cast<std::size_t>(request.width) *
        static_cast<std::size_t>(request.height);
    const int blocks = static_cast<int>(
        (pixel_count + static_cast<std::size_t>(threads) - 1) /
        static_cast<std::size_t>(threads));
    escape_kernel_fixed<Bits><<<blocks, threads>>>(
        rect, request.width, request.height, request.max_iterations,
        device_values);
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) {
        status = cudaDeviceSynchronize();
    }
    if (status != cudaSuccess) {
        error = cudaGetErrorString(status);
        release_device_memory(device_values);
        return false;
    }
    return true;
}

} // namespace

bool cuda_available() {
    static const int device_count = []() {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        return count;
    }();
    return device_count > 0;
}

bool compute_escape_cuda(const RenderRequest& request,
                         std::vector<float>& values, std::string& error) {
    error.clear();
    if (!cuda_available()) {
        error = "no CUDA device is available";
        return false;
    }
    if (request.width <= 0 || request.height <= 0 ||
        request.max_iterations <= 0 || !std::isfinite(request.left) ||
        !std::isfinite(request.top) ||
        !std::isfinite(request.pixel_width) ||
        !std::isfinite(request.pixel_height) ||
        !(request.pixel_width > 0.0) || !(request.pixel_height > 0.0)) {
        error = "invalid render request";
        return false;
    }

    FixedPointRect fixed_rect;
    if (precision_is_arbitrary(request.precision) &&
        !build_fixed_point_rect(request, fixed_rect)) {
        error = "invalid arbitrary-precision rectangle";
        return false;
    }

    const std::size_t pixel_count =
        static_cast<std::size_t>(request.width) *
        static_cast<std::size_t>(request.height);
    const std::size_t byte_count = pixel_count * sizeof(float);
    float* device_values = nullptr;
    cudaError_t status =
        cudaMalloc(reinterpret_cast<void**>(&device_values), byte_count);
    if (status != cudaSuccess) {
        return fail_cuda(device_values, error, status);
    }

    bool launched = false;
    switch (request.precision) {
    case Precision::Float:
    case Precision::Double:
        launched = launch_native(request, device_values, error);
        break;
    case Precision::Bits256:
        launched = launch_fixed<256>(request, fixed_rect, device_values,
                                     error);
        break;
    case Precision::Bits512:
        launched = launch_fixed<512>(request, fixed_rect, device_values,
                                     error);
        break;
    case Precision::Bits1024:
        launched = launch_fixed<1024>(request, fixed_rect, device_values,
                                      error);
        break;
    }
    if (!launched) {
        return false;
    }

    values.resize(pixel_count);
    status = cudaMemcpy(values.data(), device_values, byte_count,
                        cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) {
        return fail_cuda(device_values, error, status);
    }
    release_device_memory(device_values);
    return true;
}

} // namespace mandelbrot
