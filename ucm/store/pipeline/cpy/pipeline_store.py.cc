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
#include <list>
#include <set>
#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include "config_parser.h"
#include "detail/cache_policy_control.h"
#include "detail/store_health_config.h"
#include "health_breaker_store.h"
#include "library_loader.h"
#include "ucmstore_v1.h"

namespace py = pybind11;

namespace UC::PipelineStore {

constexpr Detail::TaskHandle UNHEALTHY_DUMP_TASK = 0;

class StoreNotFoundError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class StoreUnhealthyError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class PipelineStore {
    using StoreLoader = LibraryLoader<StoreV1>;
    template <typename T>
    struct BufferArrayView {
        const T* data;
        size_t num;
        BufferArrayView(const pybind11::buffer& buffer)
        {
            const auto info = buffer.request(false);
            data = static_cast<const T*>(info.ptr);
            const auto scale = sizeof(T) / info.itemsize;
            num = static_cast<size_t>(info.shape[0]) / scale;
        }
        const T* operator[](size_t i) const noexcept { return data + i; }
    };
    template <typename T>
    struct Buffer2DArrayView {
        const T* data;
        size_t rows, cols;
        Buffer2DArrayView(const pybind11::buffer& buffer)
        {
            const auto info = buffer.request(false);
            data = static_cast<const T*>(info.ptr);
            const auto scale = sizeof(T) / info.itemsize;
            rows = static_cast<size_t>(info.shape[0]) / scale;
            cols = static_cast<size_t>(info.shape[1]) / scale;
        }
        const T* operator[](size_t r) const noexcept { return data + r * cols; }
    };

    std::list<StoreLoader> loaders_;
    std::list<std::shared_ptr<StoreV1>> stores_;
    std::list<std::shared_ptr<HealthBreakerStore>> healthBreakerStores_;
    StoreV1* entry_{nullptr};

    StoreV1* StoreBack() const { return entry_; }
    [[noreturn]] static void ThrowError(const Status& s)
    {
        if (s == Status::NotFound()) { throw StoreNotFoundError{s.ToString()}; }
        if (s == Status::StoreUnhealthy()) { throw StoreUnhealthyError{s.ToString()}; }
        throw std::runtime_error{s.ToString()};
    }
    static void ThrowIfFailed(const Status& s)
    {
        if (s.Success()) { return; }
        ThrowError(s);
    }
    static Detail::StoreHealthConfig ParseHealthConfig(const py::dict& config)
    {
        Detail::StoreHealthConfig result;
        auto readSeconds = [&config](const char* name, auto defaultValue) {
            if (!config.contains(name)) { return defaultValue; }
            auto seconds = py::cast<double>(config[name]);
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::duration<double>(seconds));
        };
        if (config.contains("enabled")) { result.enabled = py::cast<bool>(config["enabled"]); }
        result.healthCheckInterval =
            readSeconds("health_check_interval_s", result.healthCheckInterval);
        result.healthCheckTimeout =
            readSeconds("health_check_timeout_s", result.healthCheckTimeout);
        if (config.contains("health_window_size")) {
            result.healthWindowSize = py::cast<size_t>(config["health_window_size"]);
        }
        if (config.contains("failure_threshold")) {
            result.failureThreshold = py::cast<size_t>(config["failure_threshold"]);
        }
        if (config.contains("passive_enabled")) {
            result.passiveEnabled = py::cast<bool>(config["passive_enabled"]);
        }
        if (config.contains("passive_window_s")) {
            result.passiveWindow =
                std::chrono::seconds{py::cast<int64_t>(config["passive_window_s"])};
        }
        if (config.contains("passive_failure_threshold")) {
            result.passiveFailureThreshold = py::cast<size_t>(config["passive_failure_threshold"]);
        }
        result.initialCooldown = readSeconds("initial_cooldown_s", result.initialCooldown);
        result.maxCooldown = readSeconds("max_cooldown_s", result.maxCooldown);
        result.stableResetAfter = readSeconds("stable_reset_after_s", result.stableResetAfter);
        if (config.contains("backoff_factor")) {
            result.backoffFactor = py::cast<double>(config["backoff_factor"]);
        }
        ThrowIfFailed(result.Validate());
        return result;
    }
    static Detail::TaskDesc MakeTaskDesc(const pybind11::buffer& ids,
                                         const pybind11::buffer& indexes,
                                         const pybind11::buffer& addrs)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        BufferArrayView<size_t> idxArr{indexes};
        Buffer2DArrayView<void*> addrArr{addrs};
        if (idArr.num != idxArr.num || idArr.num != addrArr.rows) {
            ThrowIfFailed(
                Status::InvalidParam("invalid dim: {},{},{}", idArr.num, idxArr.num, addrArr.rows));
        }
        Detail::TaskDesc desc;
        desc.reserve(idArr.num);
        for (size_t i = 0; i < idArr.num; i++) {
            Detail::Shard shard;
            shard.owner = *idArr[i];
            shard.index = *idxArr[i];
            shard.addrs.assign(addrArr[i], addrArr[i] + addrArr.cols);
            desc.push_back(std::move(shard));
        }
        return desc;
    }

public:
    PipelineStore() = default;
    ~PipelineStore()
    {
        for (auto& healthBreakerStore : healthBreakerStores_) { healthBreakerStore->Stop(); }
        healthBreakerStores_.clear();
        while (!stores_.empty()) { stores_.pop_back(); }
    }
    void Stack(const std::string& name, const std::string& path, const py::dict& dict)
    {
        py::dict storeDict(dict);
        py::dict healthDict;
        if (storeDict.contains("store_health")) {
            healthDict = py::cast<py::dict>(storeDict["store_health"]);
        }
        auto healthConfig = ParseHealthConfig(healthDict);
        if (name != "Posix" && name != "Mooncake") { healthConfig.passiveEnabled = false; }
        Detail::Dictionary config;
        ThrowIfFailed(ConfigParser::Parse(config, storeDict));
        config.Set("store_health", healthConfig);
        config.Set<StoreV1*>("store_backend", StoreBack());
        StoreLoader loader{path, "Make" + name + "Store"};
        ThrowIfFailed(loader.LoadLibrary());
        auto store = loader.CreateObject();
        if (!store) { throw std::runtime_error{"failed to create store(" + name + ")"}; }
        ThrowIfFailed(store->Setup(config));
        loaders_.push_back(std::move(loader));
        stores_.push_back(std::move(store));
        entry_ = stores_.back().get();
        // Posix tracks the health of each backend itself and fails fast when none is healthy,
        // so it does not need a store breaker.
        if (healthConfig.enabled && name != "Posix") {
            const auto storeId =
                "pipeline/" + std::to_string(stores_.size() - 1) + ":" + stores_.back()->Readme();
            auto healthBreakerStore = std::make_shared<HealthBreakerStore>();
            ThrowIfFailed(healthBreakerStore->Setup(stores_.back().get(), storeId, healthConfig));
            ThrowIfFailed(healthBreakerStore->Start());
            healthBreakerStores_.push_back(std::move(healthBreakerStore));
            entry_ = healthBreakerStores_.back().get();
        }
    }
    uintptr_t Self() const { return (uintptr_t)(void*)StoreBack(); }
    bool HasPolicyControl() { return StoreBack() && StoreBack()->GetCachePolicyControl(); }
    Detail::CachePolicyControl& PolicyControl()
    {
        auto* control = StoreBack() ? StoreBack()->GetCachePolicyControl() : nullptr;
        if (!control) { throw std::runtime_error("Store has no cache policy control capability"); }
        return *control;
    }
    py::dict PolicyBegin(const py::dict& value)
    {
        auto readId = [](py::handle input) {
            if (!py::isinstance<py::bytes>(input)) { throw std::invalid_argument("Expected block bytes"); }
            auto bytes = py::cast<std::string>(input);
            if (bytes.size() != 16) { throw std::invalid_argument("Expected 16-byte block ID"); }
            SPLI::BlockId id;
            std::memcpy(id.data(), bytes.data(), id.size());
            return id;
        };
        SPLI::RequestInput request;
        request.engineRequestId = value["engine_request_id"].cast<std::string>();
        request.sessionId = value["session_id"].cast<std::string>();
        request.resume = value.contains("resume") && value["resume"].cast<bool>();
        const auto shards = value.contains("shard_indices")
            ? value["shard_indices"].cast<std::vector<uint32_t>>() : std::vector<uint32_t>{0};
        if (shards.empty() || std::set<uint32_t>(shards.begin(), shards.end()).size() != shards.size()) {
            throw std::invalid_argument("Expected unique native shard indices");
        }
        for (auto item : value["full_path"]) {
            auto block = py::cast<py::dict>(item);
            SPLI::LogicalBlock logical{readId(block["identity"]), {}};
            for (auto member : block["physical_ids"]) {
                const auto id = readId(member);
                for (auto shard : shards) { logical.members.push_back({id, 0, shard}); }
            }
            request.fullPath.push_back(std::move(logical));
        }
        auto result = PolicyControl().Begin(request);
        if (!result) { ThrowError(result.Error()); }
        const auto& observation = result.Value();
        py::dict derived;
        derived["engine_request_id"] = observation.engineRequestId;
        derived["session_id"] = observation.sessionId;
        derived["lifecycle_id"] = observation.lifecycleId;
        derived["round_index"] = observation.round;
        derived["sequence"] = observation.observationSequence;
        derived["before_bytes"] = observation.beforeBytes;
        derived["after_bytes"] = observation.afterBytes;
        return derived;
    }
    void PolicyEnd(const std::string& request, bool succeeded)
    {
        ThrowIfFailed(PolicyControl().End(request, succeeded));
    }
    py::list PolicyClose(const std::string& session, const std::string& lifecycle)
    {
        auto result = PolicyControl().Close({session, lifecycle});
        if (!result) { ThrowError(result.Error()); }
        py::list refs;
        for (const auto& ref : result.Value()) {
            refs.append(py::make_tuple(py::bytes(reinterpret_cast<const char*>(ref.key.block.data()), 16),
                                        ref.key.rank, ref.key.shard, ref.generation));
        }
        return refs;
    }
    py::dict PolicyAudit(bool verify, const std::string& request)
    {
        auto result = PolicyControl().Audit(verify, request);
        if (!result) { ThrowError(result.Error()); }
        const auto& value = result.Value();
        py::dict audit;
        audit["history_observed"] = value.historyObserved;
        audit["history_first_request"] = value.historyFirstRequest;
        audit["history_request_id"] = value.historyRequestId;
        audit["history_target_bytes"] = value.historyTargetBytes;
        audit["dram_history_resident_bytes"] = value.dramHistoryResidentBytes;
        audit["completed_requests"] = value.completedRequests;
        audit["active_requests"] = value.activeRequests;
        audit["max_active_requests"] = value.maxActiveRequests;
        audit["ready_resident_bytes"] = value.readyResidentBytes;
        audit["last_residency_sequence"] = value.lastResidencySequence;
        audit["failed"] = value.failed;
        audit["submitted_tasks"] = value.submittedTasks;
        audit["settled_tasks"] = value.settledTasks;
        audit["pending_tasks"] = value.pendingTasks;
        audit["eviction_policy"] = value.evictionPolicy;
        audit["algorithm_runtime"] = value.algorithmRuntime;
        audit["prediction_enabled"] = value.predictionEnabled;
        audit["native_snapshot_verified"] = value.nativeSnapshotVerified;
        audit["normal_capacity_bytes"] = value.normalCapacityBytes;
        audit["slot_bytes"] = value.slotBytes;
        audit["logical_block_bytes"] = value.logicalBlockBytes;
        audit["residency_enabled"] = value.residencyEnabled;
        audit["native_ready_slots"] = value.nativeReadySlots;
        audit["native_loading_slots"] = value.nativeLoadingSlots;
        audit["native_failed_slots"] = value.nativeFailedSlots;
        audit["native_pinned_slots"] = value.nativePinnedSlots;
        audit["native_free_slots"] = value.nativeFreeSlots;
        audit["capacity_bytes"] = value.capacityBytes;
        audit["policy_capacity_bytes"] = value.policyCapacityBytes;
        audit["cache_rank"] = value.cacheRank;
        audit["cache_rank_count"] = value.cacheRankCount;
        audit["shared_cache"] = value.sharedCache;
        audit["pressure_calls"] = value.pressureCalls;
        audit["evictions"] = value.evictions;
        audit["rejected_evictions"] = value.rejectedEvictions;
        audit["no_victim"] = value.noVictim;
        audit["dram_load_shards"] = value.dramLoadShards;
        audit["posix_load_shards"] = value.posixLoadShards;
        audit["last_load_from_posix"] = value.lastLoadFromPosix;
        audit["load_shards_by_index"] = value.loadShardsByIndex;
        audit["control_timing_enabled"] = value.controlTimingEnabled;
        audit["control_lock_calls"] = value.controlLockCalls;
        audit["control_lock_wait_ms"] = value.controlLockWaitMs;
        audit["control_lock_held_ms"] = value.controlLockHeldMs;
        audit["control_cpu_ms"] = value.controlCpuMs;
        if (!value.controlProfile.empty()) { audit["control_profile"] = value.controlProfile; }
        audit["ghost_build_ms"] = value.ghostBuildMs;
        audit["score_build_ms"] = value.scoreBuildMs;
        audit["ghost_cpu_ms"] = value.ghostCpuMs;
        audit["score_cpu_ms"] = value.scoreCpuMs;
        audit["ghost_published"] = value.ghostPublished;
        audit["score_published"] = value.scorePublished;
        audit["background_pending"] = value.backgroundPending;
        return audit;
    }
    pybind11::bytes Lookup(const pybind11::buffer& ids)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        // Read Python buffers and build Python results with the GIL held;
        // native storage waits must not block other Python threads.
        auto res = [&] {
            pybind11::gil_scoped_release release;
            return StoreBack()->Lookup(idArr.data, idArr.num);
        }();
        if (res) {
            auto& v = res.Value();
            return pybind11::bytes(reinterpret_cast<const char*>(v.data()), v.size());
        }
        ThrowError(res.Error());
    }
    ssize_t LookupOnPrefix(const pybind11::buffer& ids)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        auto res = [&] {
            pybind11::gil_scoped_release release;
            return StoreBack()->LookupOnPrefix(idArr.data, idArr.num);
        }();
        if (res) { return res.Value(); }
        ThrowError(res.Error());
    }
    ssize_t LookupOnReverse(const pybind11::buffer& ids)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        auto res = [&] {
            pybind11::gil_scoped_release release;
            return StoreBack()->LookupOnReverse(idArr.data, idArr.num);
        }();
        if (res) { return res.Value(); }
        ThrowError(res.Error());
    }
    void Prefetch(const pybind11::buffer& ids)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        StoreBack()->Prefetch(idArr.data, idArr.num);
    }
    Detail::TaskHandle Load(const pybind11::buffer& ids, const pybind11::buffer& indexes,
                            const pybind11::buffer& addrs, uintptr_t prerequisite_handle = 0,
                            const std::string& request = "", uint64_t operation = 0)
    {
        auto desc = MakeTaskDesc(ids, indexes, addrs);
        desc.brief = "Load";
        desc.prerequisiteHandle = prerequisite_handle;
        if (!request.empty() || operation) {
            desc.policyContext = std::make_shared<const Detail::PolicyTaskContext>(request, operation);
        }
        auto res = StoreBack()->Load(std::move(desc));
        if (res) { return res.Value(); }
        ThrowError(res.Error());
    }
    Detail::TaskHandle Dump(const pybind11::buffer& ids, const pybind11::buffer& indexes,
                            const pybind11::buffer& addrs, uintptr_t prerequisite_handle = 0,
                            const std::string& request = "", uint64_t operation = 0)
    {
        auto desc = MakeTaskDesc(ids, indexes, addrs);
        desc.brief = "Dump";
        desc.prerequisiteHandle = prerequisite_handle;
        if (!request.empty() || operation) {
            desc.policyContext = std::make_shared<const Detail::PolicyTaskContext>(request, operation);
        }
        auto res = StoreBack()->Dump(desc);
        if (res) { return res.Value(); }
        if (res.Error() == Status::StoreUnhealthy()) { return UNHEALTHY_DUMP_TASK; }
        ThrowError(res.Error());
    }
    bool Check(Detail::TaskHandle taskId)
    {
        if (taskId == UNHEALTHY_DUMP_TASK) { return true; }
        auto res = StoreBack()->Check(taskId);
        if (res) { return res.Value(); }
        ThrowError(res.Error());
    }
    void Wait(Detail::TaskHandle taskId)
    {
        if (taskId == UNHEALTHY_DUMP_TASK) { ThrowError(Status::StoreUnhealthy()); }
        auto status = Status::OK();
        {
            pybind11::gil_scoped_release release;
            status = StoreBack()->Wait(taskId);
        }
        ThrowIfFailed(status);
    }
};

}  // namespace UC::PipelineStore

PYBIND11_MODULE(ucmpipelinestore, m)
{
    using namespace UC::PipelineStore;
    m.attr("project") = UCM_PROJECT_NAME;
    m.attr("version") = UCM_PROJECT_VERSION;
    m.attr("commit_id") = UCM_COMMIT_ID;
    m.attr("build_type") = UCM_BUILD_TYPE;
    auto errors = py::module_::import("ucm.store.pipeline.errors");
    py::register_exception<StoreNotFoundError>(m, "StoreNotFoundError",
                                               errors.attr("StoreNotFoundError").ptr());
    py::register_exception<StoreUnhealthyError>(m, "StoreUnhealthyError",
                                                errors.attr("StoreUnhealthyError").ptr());
    auto s = py::class_<PipelineStore, std::unique_ptr<PipelineStore>>(m, "PipelineStore");
    s.def(py::init<>());
    s.def("Stack", &PipelineStore::Stack);
    s.def("Self", &PipelineStore::Self);
    s.def("HasPolicyControl", &PipelineStore::HasPolicyControl);
    s.def("PolicyBegin", &PipelineStore::PolicyBegin);
    s.def("PolicyEnd", &PipelineStore::PolicyEnd);
    s.def("PolicyClose", &PipelineStore::PolicyClose);
    s.def("PolicyAudit", &PipelineStore::PolicyAudit, py::arg("verify") = true, py::arg("request") = "");
    s.def("Lookup", &PipelineStore::Lookup, py::arg("ids").noconvert());
    s.def("LookupOnPrefix", &PipelineStore::LookupOnPrefix, py::arg("ids").noconvert());
    s.def("LookupOnReverse", &PipelineStore::LookupOnReverse, py::arg("ids").noconvert());
    s.def("Prefetch", &PipelineStore::Prefetch, py::arg("ids").noconvert());
    s.def("Load", &PipelineStore::Load, py::arg("ids").noconvert(), py::arg("indexes").noconvert(),
          py::arg("addrs").noconvert(), py::arg("prerequisite_handle") = 0,
          py::arg("request") = "", py::arg("operation") = 0);
    s.def("Dump", &PipelineStore::Dump, py::arg("ids").noconvert(), py::arg("indexes").noconvert(),
          py::arg("addrs").noconvert(), py::arg("prerequisite_handle") = 0,
          py::arg("request") = "", py::arg("operation") = 0);
    s.def("Check", &PipelineStore::Check);
    s.def("Wait", &PipelineStore::Wait);
}
