// SPDX-License-Identifier: MIT
#pragma once
#include <unordered_map>
#include "ucmstore_v1.h"

namespace UC::Cache2 {
// Optional Cache interface for serving-side lifecycle events. Does not alter
// StoreV1, TaskDesc, or the transfer path through the backend health breaker.
class __attribute__((visibility("default"))) SessionEvents {
public:
    using PolicyMetrics = std::unordered_map<std::string, double>;
    virtual ~SessionEvents() = default;
    struct Request {
        Detail::BlockId digest;
        uint64_t token;
        std::vector<Detail::BlockId> blocks;
    };
    virtual void TraceRequests(uint64_t task, const std::vector<Request>& requests) noexcept = 0;
    virtual Expected<uint64_t> OpenSession() = 0;
    virtual Status Observe(uint64_t token, const std::vector<Detail::BlockId>& blocks) = 0;
    virtual Status PolicySnapshot(PolicyMetrics& metrics) = 0;
    virtual Status CompleteSession(uint64_t token) = 0;
};
} // namespace UC::Cache2
