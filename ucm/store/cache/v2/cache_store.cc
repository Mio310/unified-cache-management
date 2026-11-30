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
#include <exception>
#include <memory>
#include <string>
#include <sys/types.h>
#include <vector>
#include "buffer_manager.h"
#include "session_events.h"
#include "global_config.h"
#include "logger/logger.h"
#include "trans/cuda/gdr/gdr_config.h"
#include "trans_manager.h"
#include "trans_task.h"
#include "ucmstore_v1.h"

namespace UC::Cache2 {

class Store : public StoreV1, public SessionEvents {
    BufferManager<> bufferMgr_;
    std::unique_ptr<Trans::GdrKVBufferConfig> gpuKvBufferRegistrations_;
    TransManager<> transMgr_;
    bool transEnable_{false};
    bool tailEnabled_{false};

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
            if (s = transMgr_.Setup(config, bufferMgr_.GetTransBuffer()); s.Failure()) { return s; }
            transEnable_ = true;
        }
        tailEnabled_ = config.enableDramTailEviction;
        return Status::OK();
    }
    void TraceRequests(uint64_t task, const std::vector<Request>& requests) noexcept override
    {
        auto* buffer = bufferMgr_.GetTransBuffer();
        for (const auto& request : requests) {
            for (const auto& block : request.blocks) {
                buffer->Trace({PolicyEvent::Request, block, request.digest, 0, request.token, task});
            }
        }
    }
    Expected<uint64_t> OpenSession() override
    {
        auto* metadata = bufferMgr_.GetTransBuffer()->SessionMetadata();
        if (!metadata) { return Status::Unsupported(); }
        uint64_t token = 0;
        auto status = SessionStatus(metadata->OpenSession(token));
        if (status.Failure()) { return status; }
        return token;
    }
    Status Observe(uint64_t token, const std::vector<Detail::BlockId>& blocks) override
    {
        auto* metadata = bufferMgr_.GetTransBuffer()->SessionMetadata();
        return metadata ? SessionStatus(metadata->Observe(token, blocks)) : Status::Unsupported();
    }
    Expected<TailMetadata::PolicyMetrics> PolicySnapshot() override
    {
        auto* metadata = bufferMgr_.GetTransBuffer()->SessionMetadata();
        if (!metadata) { return Status::Unsupported(); }
        TailMetadata::PolicyMetrics metrics;
        auto status = SessionStatus(metadata->Snapshot(metrics));
        if (status.Failure()) { return status; }
        return metrics;
    }
    Status CompleteSession(uint64_t token) override
    {
        auto* metadata = bufferMgr_.GetTransBuffer()->SessionMetadata();
        return metadata ? SessionStatus(metadata->CompleteSession(token)) : Status::Unsupported();
    }
    std::string Readme() const override { return "CacheStore"; }
    bool SupportsBlockRelations() const override { return tailEnabled_; }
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
    Status Wait(Detail::TaskHandle taskId) override { return transMgr_.Wait(taskId); }

private:
    static Status SessionStatus(TailMetadata::Result result)
    {
        switch (result) {
            case TailMetadata::Result::Ok: return Status::OK();
            case TailMetadata::Result::Full: return Status::NoSpace();
            case TailMetadata::Result::Busy: return Status::Retry();
            case TailMetadata::Result::Invalid: return Status::Unsupported();
            default: return Status::Error("cache2 session metadata unavailable");
        }
    }
    Expected<Detail::TaskHandle> Submit(Task::Type type, Detail::TaskDesc desc)
    {
        if (!transEnable_) { return Status::Error("transfer is not enabled"); }
        try {
            auto relationToken = bufferMgr_.GetTransBuffer()->RegisterRelations(desc);
            if (!relationToken) { return relationToken.Error(); }
            auto lease = std::make_shared<Buffer::RelationToken>(std::move(relationToken).Value());
            Task task{type, std::move(desc)};
            bufferMgr_.GetTransBuffer()->TraceDemand(task.desc, type == Task::Type::LOAD, task.id);
            task.relationLease = std::move(lease);
            return transMgr_.Submit(std::move(task));
        } catch (const std::exception& e) {
            return Status::Error(e.what());
        }
    }
};

}  // namespace UC::Cache2

/* Platforms using Cache2, including simu, share this entry point. */
extern "C" UC::StoreV1* MakeCacheStore() { return new UC::Cache2::Store(); }
