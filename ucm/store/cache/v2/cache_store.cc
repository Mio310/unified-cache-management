/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
#include <cstddef>
#include <cstdint>
#include <string>
#include <sys/types.h>
#include <vector>
#include "buffer_manager.h"
#include "spli_control.h"
#include "global_config.h"
#include "logger/logger.h"
#include "trans/cuda/gdr/gdr_config.h"
#include "trans_manager.h"
#include "trans_task.h"
#include "ucmstore_v1.h"

namespace UC::Cache2 {

class Store : public StoreV1 {
    std::unique_ptr<SpliControl> policyControl_;
    BufferManager<> bufferMgr_;
    std::unique_ptr<Trans::GdrKVBufferConfig> gpuKvBufferRegistrations_;
    TransManager<> transMgr_;
    bool transEnable_{false};

public:
    Status Setup(const Detail::Dictionary& inConfig) override
    {
        auto config = Config::From(inConfig);
        auto s = config.Validate();
        if (s.Failure()) {
            UC_ERROR("Failed to check config: {}.", s);
            return s;
        }
        config.Show();
        s = Trans::GdrKVBufferConfig::Validate(config.gpuKvBufferAddrs, config.gpuKvBufferSizes);
        if (s.Failure()) { return s; }
        if (config.deviceId >= 0 && !config.gpuKvBufferAddrs.empty()) {
            gpuKvBufferRegistrations_ = std::make_unique<Trans::GdrKVBufferConfig>();
            s = gpuKvBufferRegistrations_->Register(config.gpuKvBufferAddrs,
                                                    config.gpuKvBufferSizes);
            if (s.Failure()) { return s; }
        }
        if (s = bufferMgr_.Setup(config); s.Failure()) { return s; }
        if (config.deviceId >= 0) {
            if (config.requestControl || config.spliControlAudit || config.evictionPolicy == "spli") {
                auto* buffer = bufferMgr_.GetTransBuffer();
                policyControl_ = std::make_unique<SpliControl>(
                    buffer->Capacity() * (config.shareBufferEnable ? buffer->RankCount() : 1),
                    config.spliLogicalBytes, config.evictionPolicy == "spli" ? buffer : nullptr,
                    config.requestControl && config.evictionPolicy == "clock",
                    buffer->NormalCapacity(), buffer->SlotSize(), buffer, config.shareBufferEnable);
            }
            if (s = transMgr_.Setup(config, bufferMgr_.GetTransBuffer()); s.Failure()) { return s; }
            transEnable_ = true;
        }
        return Status::OK();
    }
    std::string Readme() const override { return "CacheStore"; }
    Expected<std::vector<uint8_t>> Lookup(const Detail::BlockId* blocks, size_t num) override
    {
        return bufferMgr_.Lookup(blocks, num);
    }
    Expected<ssize_t> LookupOnPrefix(const Detail::BlockId* blocks, size_t num) override
    {
        return bufferMgr_.LookupOnPrefix(blocks, num);
    }
    Expected<ssize_t> LookupOnReverse(const Detail::BlockId* blocks, size_t num) override
    {
        return bufferMgr_.LookupOnReverse(blocks, num);
    }
    void Prefetch(const Detail::BlockId* blocks, size_t num) override
    {
        bufferMgr_.Prefetch(blocks, num);
    }
    Expected<Detail::TaskHandle> Load(Detail::TaskDesc task) override
    {
        return Submit(Task::Type::LOAD, std::move(task));
    }
    Expected<Detail::TaskHandle> Dump(Detail::TaskDesc task) override
    {
        return Submit(Task::Type::DUMP, std::move(task));
    }
    Expected<bool> Check(Detail::TaskHandle taskId) override { return transMgr_.Check(taskId); }
    Status Wait(Detail::TaskHandle taskId) override
    {
        auto status = transMgr_.Wait(taskId);
        if (policyControl_) { policyControl_->Settled(taskId, status); }
        return status;
    }
    Detail::CachePolicyControl* GetCachePolicyControl() noexcept override { return policyControl_.get(); }

private:
    Expected<Detail::TaskHandle> Submit(Task::Type type, Detail::TaskDesc task)
    {
        if (task.policyContext && !task.policyContext->Valid()) {
            return Status::InvalidParam("invalid cache policy task context");
        }
        if (!transEnable_) { return Status::Error("transfer is not enabled"); }
        if (policyControl_) {
            return policyControl_->Submit(task, [&] { return transMgr_.Submit({type, task}); });
        }
        return transMgr_.Submit({type, std::move(task)});
    }
};

}  // namespace UC::Cache2

/* Platforms using Cache2, including simu, share this entry point. */
extern "C" uint32_t UcmCacheCoreVersion() { return 2; }
extern "C" UC::StoreV1* MakeCacheStore() { return new UC::Cache2::Store(); }
