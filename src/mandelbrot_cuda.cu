#include "mandelbrot_render.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace mandelbrot {
namespace {

__device__ float escape_value(double c_re, double c_im, int max_iterations) {
    double z_re = 0.0;
    double z_im = 0.0;
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const double next_re = z_re * z_re - z_im * z_im + c_re;
        const double next_im = 2.0 * z_re * z_im + c_im;
        z_re = next_re;
        z_im = next_im;

        const double radius_squared = z_re * z_re + z_im * z_im;
        if (!(radius_squared <= 4.0)) {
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
    }
    return 0.0f;
}

__global__ void escape_kernel(const mandelbrot::RenderRequest request,
                              float* values) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = request.width * request.height;
    if (pixel >= total) {
        return;
    }

    const int x = pixel % request.width;
    const int y = pixel / request.width;
    const double c_re =
        request.left +
        (static_cast<double>(x) + 0.5) * request.pixel_width;
    const double c_im =
        request.top -
        (static_cast<double>(y) + 0.5) * request.pixel_height;
    values[pixel] = escape_value(c_re, c_im, request.max_iterations);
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

    const int threads = 256;
    const int blocks = static_cast<int>(
        (pixel_count + static_cast<std::size_t>(threads) - 1) /
        static_cast<std::size_t>(threads));
    escape_kernel<<<blocks, threads>>>(request, device_values);
    status = cudaGetLastError();
    if (status == cudaSuccess) {
        status = cudaDeviceSynchronize();
    }
    if (status != cudaSuccess) {
        return fail_cuda(device_values, error, status);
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
