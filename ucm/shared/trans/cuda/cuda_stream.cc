/**
 * MIT License
 *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#include "cuda_stream.h"
#include <cstdlib>

namespace UC::Trans {

CudaStream::~CudaStream()
{
    if (stream_ != nullptr) { (void)cudaStreamDestroy(stream_); }
}

Status CudaStream::Setup()
{
    const char* batch = std::getenv("UCM_CUDA_BATCH_H2D");
    batchH2D_ = batch && std::string(batch) == "1";
#if CUDART_VERSION < 12080
    if (batchH2D_) { return Status::Unsupported("batch H2D requires CUDA 12.8 or newer"); }
#endif
    auto ret = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (ret != cudaSuccess) { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

Status CudaStream::DeviceToHost(void* device, void* host, size_t size)
{
    auto ret = cudaMemcpy(host, device, size, cudaMemcpyDeviceToHost);
    if (ret != cudaSuccess) [[unlikely]] { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

Status CudaStream::DeviceToHost(void* device[], void* host[], size_t size, size_t number)
{
    auto s = DeviceToHostAsync(device, host, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status CudaStream::DeviceToHost(void* device[], void* host, size_t size, size_t number)
{
    auto s = DeviceToHostAsync(device, host, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status CudaStream::DeviceToHostAsync(void* device, void* host, size_t size)
{
    auto ret = cudaMemcpyAsync(host, device, size, cudaMemcpyDeviceToHost, stream_);
    if (ret != cudaSuccess) [[unlikely]] { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

Status CudaStream::DeviceToHostAsync(void* device[], void* host[], size_t size, size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto s = DeviceToHostAsync(device[i], host[i], size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status CudaStream::DeviceToHostAsync(void* device[], void* host, size_t size, size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto pHost = (void*)(((int8_t*)host) + size * i);
        auto s = DeviceToHostAsync(device[i], pHost, size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status CudaStream::HostToDevice(void* host, void* device, size_t size)
{
    auto ret = cudaMemcpy(device, host, size, cudaMemcpyHostToDevice);
    if (ret != cudaSuccess) [[unlikely]] { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

Status CudaStream::HostToDevice(void* host[], void* device[], size_t size, size_t number)
{
    auto s = HostToDeviceAsync(host, device, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status CudaStream::HostToDevice(void* host, void* device[], size_t size, size_t number)
{
    auto s = HostToDeviceAsync(host, device, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status CudaStream::HostToDeviceAsync(void* host, void* device, size_t size)
{
    auto ret = cudaMemcpyAsync(device, host, size, cudaMemcpyHostToDevice, stream_);
    if (ret != cudaSuccess) [[unlikely]] { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

Status CudaStream::HostToDeviceAsync(void* host[], void* device[], size_t size, size_t number)
{
    if (batchH2D_ && number > 1) {
        std::vector<size_t> sizes(number, size);
        return HostToDeviceBatchAsync(host, device, sizes.data(), number);
    }
    for (size_t i = 0; i < number; i++) {
        auto s = HostToDeviceAsync(host[i], device[i], size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status Trans::CudaStream::HostToDeviceAsync(void* host, void* device[], size_t size, size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto pHost = (void*)(((int8_t*)host) + size * i);
        auto s = HostToDeviceAsync(pHost, device[i], size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

// One native KV block has independent layer fragments. Stream source order
// preserves upstream events; Cache2 retains the pinned handle through sync.
Status CudaStream::HostToDeviceAsync(void* host, void* device[], const std::vector<size_t>& sizes)
{
#if CUDART_VERSION >= 12080
    if (batchH2D_) {
        std::vector<void*> sources, destinations;
        std::vector<size_t> lengths;
        sources.reserve(sizes.size()); destinations.reserve(sizes.size()); lengths.reserve(sizes.size());
        size_t offset = 0;
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (sizes[i] && device[i]) {
                sources.push_back(static_cast<char*>(host) + offset);
                destinations.push_back(device[i]);
                lengths.push_back(sizes[i]);
            }
            offset += sizes[i];
        }
        if (sources.empty()) { return Status::OK(); }
        return HostToDeviceBatchAsync(sources.data(), destinations.data(), lengths.data(),
                                     sources.size());
    }
#endif
    return Stream::HostToDeviceAsync(host, device, sizes);
}

Status CudaStream::HostToDeviceBatchAsync(void** host, void** device, size_t* sizes, size_t number)
{
#if CUDART_VERSION >= 12080
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t first = 0;
#if CUDART_VERSION >= 13000
    auto ret = cudaMemcpyBatchAsync(device, host, sizes, number,
        &attributes, &first, 1, stream_);
#else
    size_t failure = 0;
    auto ret = cudaMemcpyBatchAsync(device, host, sizes, number,
        &attributes, &first, 1, &failure, stream_);
#endif
    if (ret != cudaSuccess) { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
#else
    return Status::Unsupported("batch H2D requires CUDA 12.8 or newer");
#endif
}

Status CudaStream::DeviceToDevice(void* source, void* destination, size_t size)
{
    auto ret = cudaMemcpy(destination, source, size, cudaMemcpyDeviceToDevice);
    if (ret != cudaSuccess) [[unlikely]] { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

Status CudaStream::DeviceToDevice(void* source[], void* destination[], size_t size, size_t number)
{
    auto s = DeviceToDeviceAsync(source, destination, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status CudaStream::DeviceToDevice(void* source[], void* destination, size_t size, size_t number)
{
    auto s = DeviceToDeviceAsync(source, destination, size, number);
    if (s.Failure()) [[unlikely]] { return s; }
    return Synchronized();
}

Status CudaStream::DeviceToDeviceAsync(void* source, void* destination, size_t size)
{
    auto ret = cudaMemcpyAsync(destination, source, size, cudaMemcpyDeviceToDevice, stream_);
    if (ret != cudaSuccess) [[unlikely]] { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

Status CudaStream::DeviceToDeviceAsync(void* source[], void* destination[], size_t size,
                                       size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto s = DeviceToDeviceAsync(source[i], destination[i], size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

Status CudaStream::DeviceToDeviceAsync(void* source[], void* destination, size_t size,
                                       size_t number)
{
    for (size_t i = 0; i < number; i++) {
        auto pDestination = static_cast<void*>(static_cast<int8_t*>(destination) + size * i);
        auto s = DeviceToDeviceAsync(source[i], pDestination, size);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    return Status::OK();
}

using Closure = std::function<void(bool)>;

static void Trampoline(cudaStream_t stream, cudaError_t err, void* data)
{
    (void)stream;
    auto c = static_cast<Closure*>(data);
    (*c)(err == cudaSuccess);
    delete c;
}

Status Trans::CudaStream::AppendCallback(std::function<void(bool)> cb)
{
    auto c = new (std::nothrow) Closure{std::move(cb)};
    if (!c) [[unlikely]] { return Status::Error("out of memory for appending callback"); }
    auto ret = cudaStreamAddCallback(stream_, Trampoline, c, 0);
    if (ret != cudaSuccess) [[unlikely]] {
        delete c;
        return Status{ret, cudaGetErrorString(ret)};
    }
    return Status::OK();
}

Status Trans::CudaStream::Synchronized()
{
    auto ret = cudaStreamSynchronize(stream_);
    if (ret != cudaSuccess) [[unlikely]] { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

Status Trans::CudaStream::WaitEvent(const Event& event)
{
    if (!event.Valid()) { return Status::OK(); }
    auto ret = cudaStreamWaitEvent(stream_, reinterpret_cast<cudaEvent_t>(event.NativeHandle()), 0);
    if (ret != cudaSuccess) [[unlikely]] { return Status{ret, cudaGetErrorString(ret)}; }
    return Status::OK();
}

}  // namespace UC::Trans
