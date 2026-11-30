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
#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include "cache/v2/session_events.h"
#include "config_parser.h"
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
                                         const pybind11::buffer& addrs,
                                         const pybind11::object& positions)
    {
        BufferArrayView<Detail::BlockId> idArr{ids};
        BufferArrayView<size_t> idxArr{indexes};
        Buffer2DArrayView<void*> addrArr{addrs};
        if (idArr.num != idxArr.num || idArr.num != addrArr.rows) {
            ThrowIfFailed(
                Status::InvalidParam("invalid dim: {},{},{}", idArr.num, idxArr.num, addrArr.rows));
        }
        std::vector<std::uint32_t> prefixPositions;
        if (!positions.is_none()) {
            const auto positionsBuffer = pybind11::cast<pybind11::buffer>(positions);
            BufferArrayView<std::uint32_t> posArr{positionsBuffer};
            if (posArr.num != idArr.num) {
                ThrowIfFailed(Status::InvalidParam("positions dim: {} != ids dim: {}", posArr.num,
                                                   idArr.num));
            }
            prefixPositions.assign(posArr.data, posArr.data + posArr.num);
        }
        Detail::TaskDesc desc;
        desc.reserve(idArr.num);
        for (size_t i = 0; i < idArr.num; i++) {
            Detail::Shard shard;
            shard.owner = *idArr[i];
            shard.index = *idxArr[i];
            shard.addrs.assign(addrArr[i], addrArr[i] + addrArr.cols);
            shard.prefixPosition = prefixPositions.empty()
                                       ? Detail::kUnmarkedPrefixDepth
                                       : prefixPositions[i];
            desc.push_back(std::move(shard));
        }
        return desc;
    }

    static void SetBlockRelations(Detail::TaskDesc& desc, const py::object& relations)
    {
        if (relations.is_none()) { return; }
        auto parseId = [](const py::handle& value) {
            if (!py::isinstance<py::bytes>(value)) {
                throw py::value_error("block relation IDs must be bytes");
            }
            auto raw = py::cast<std::string>(value);
            Detail::BlockId result{};
            if (raw.size() != result.size()) {
                throw py::value_error("block relation IDs must be 16 bytes");
            }
            std::memcpy(result.data(), raw.data(), result.size());
            return result;
        };
        for (const auto& item : py::cast<py::iterable>(relations)) {
            auto pair = py::cast<py::sequence>(item);
            if (py::len(pair) != 2) {
                throw py::value_error("a block relation must contain child and parent");
            }
            Detail::BlockRelation relation;
            py::object child = pair[0];
            py::object parent = pair[1];
            relation.child = parseId(child);
            relation.isRoot = parent.is_none();
            if (!relation.isRoot) { relation.parent = parseId(parent); }
            desc.blockRelations.push_back(relation);
        }
    }

    void RequireBlockRelationsSupport(const Detail::TaskDesc& desc) const
    {
        // Do not hand relations to a store that might silently discard them.
        // Wrapper stores must explicitly forward the capability from the
        // consuming store; all other stores default to unsupported.
        if (!desc.blockRelations.empty() &&
            (StoreBack() == nullptr || !StoreBack()->SupportsBlockRelations())) {
            throw std::runtime_error("block relations are not supported by this pipeline");
        }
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
    Cache2::SessionEvents& SessionControl()
    {
        auto* control = stores_.empty() ? nullptr :
            dynamic_cast<Cache2::SessionEvents*>(stores_.back().get());
        if (!control) { throw std::runtime_error("session events require a Cache pipeline"); }
        return *control;
    }
    using ContextList = std::vector<Cache2::SessionEvents::Request>;
    ContextList ParseTraceRequests(const py::object& value)
    {
        ContextList result;
        if (value.is_none()) { return result; }
        SessionControl();
        using Row = std::tuple<std::string, uint64_t, std::string>;
        for (const auto& [digest, token, packed] : py::cast<std::vector<Row>>(value)) {
            Cache2::SessionEvents::Request request;
            if (digest.size() != request.digest.size() || packed.size() % sizeof(Detail::BlockId)) {
                throw py::value_error("invalid cache trace context");
            }
            std::memcpy(request.digest.data(), digest.data(), digest.size());
            request.token = token;
            request.blocks.resize(packed.size() / sizeof(Detail::BlockId));
            if (!packed.empty()) { std::memcpy(request.blocks.data(), packed.data(), packed.size()); }
            result.push_back(std::move(request));
        }
        return result;
    }
    std::unordered_map<std::string, double> PolicySnapshot()
    {
        auto metrics = SessionControl().PolicySnapshot();
        if (!metrics) { ThrowError(metrics.Error()); }
        return std::move(metrics).Value();
    }
    uint64_t OpenSession()
    {
        auto token = SessionControl().OpenSession();
        if (!token) { ThrowError(token.Error()); }
        return token.Value();
    }
    void Observe(uint64_t token, const py::bytes& packed)
    {
        const auto data = packed.cast<std::string>();
        if (data.size() % sizeof(Detail::BlockId)) { throw py::value_error("invalid block IDs"); }
        std::vector<Detail::BlockId> blocks(data.size() / sizeof(Detail::BlockId));
        if (!blocks.empty()) { std::memcpy(blocks.data(), data.data(), data.size()); }
        py::gil_scoped_release release;
        ThrowIfFailed(SessionControl().Observe(token, blocks));
    }
    void CompleteSession(uint64_t token) { ThrowIfFailed(SessionControl().CompleteSession(token)); }
    uintptr_t Self() const { return (uintptr_t)(void*)StoreBack(); }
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
                            bool distribute_backend_load = false,
                            const py::object& block_relations = py::none(),
                            const py::object& trace_requests = py::none())
    {
        auto contexts = ParseTraceRequests(trace_requests);
        auto desc = MakeTaskDesc(ids, indexes, addrs, py::none());
        desc.brief = "Load";
        desc.prerequisiteHandle = prerequisite_handle;
        desc.distributeBackendLoad = distribute_backend_load;
        SetBlockRelations(desc, block_relations);
        RequireBlockRelationsSupport(desc);
        auto res = StoreBack()->Load(std::move(desc));
        if (res) {
            if (!contexts.empty()) { SessionControl().TraceRequests(res.Value(), contexts); }
            return res.Value();
        }
        ThrowError(res.Error());
    }
    Detail::TaskHandle Dump(const pybind11::buffer& ids, const pybind11::buffer& indexes,
                            const pybind11::buffer& addrs, uintptr_t prerequisite_handle = 0,
                            const py::object& positions = py::none(),
                            const py::object& block_relations = py::none(),
                            const py::object& trace_requests = py::none())
    {
        auto contexts = ParseTraceRequests(trace_requests);
        auto desc = MakeTaskDesc(ids, indexes, addrs, positions);
        desc.brief = "Dump";
        desc.prerequisiteHandle = prerequisite_handle;
        SetBlockRelations(desc, block_relations);
        RequireBlockRelationsSupport(desc);
        auto res = StoreBack()->Dump(desc);
        if (res) {
            if (!contexts.empty()) { SessionControl().TraceRequests(res.Value(), contexts); }
            return res.Value();
        }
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
    s.def("PolicySnapshot", &PipelineStore::PolicySnapshot, py::call_guard<py::gil_scoped_release>());
    s.def("OpenSession", &PipelineStore::OpenSession, py::call_guard<py::gil_scoped_release>());
    s.def("ObserveSession", &PipelineStore::Observe);
    s.def("CompleteSession", &PipelineStore::CompleteSession, py::call_guard<py::gil_scoped_release>());
    s.def("Self", &PipelineStore::Self);
    s.def("Lookup", &PipelineStore::Lookup, py::arg("ids").noconvert());
    s.def("LookupOnPrefix", &PipelineStore::LookupOnPrefix, py::arg("ids").noconvert());
    s.def("LookupOnReverse", &PipelineStore::LookupOnReverse, py::arg("ids").noconvert());
    s.def("Prefetch", &PipelineStore::Prefetch, py::arg("ids").noconvert());
    s.def("Load", &PipelineStore::Load, py::arg("ids").noconvert(), py::arg("indexes").noconvert(),
          py::arg("addrs").noconvert(), py::arg("prerequisite_handle") = 0,
          py::arg("distribute_backend_load") = false, py::arg("block_relations") = py::none(), py::arg("trace_requests") = py::none());
    s.def("Dump", &PipelineStore::Dump, py::arg("ids").noconvert(), py::arg("indexes").noconvert(),
          py::arg("addrs").noconvert(), py::arg("prerequisite_handle") = 0,
          py::arg("positions") = py::none(), py::arg("block_relations") = py::none(), py::arg("trace_requests") = py::none());
    s.def("Check", &PipelineStore::Check);
    s.def("Wait", &PipelineStore::Wait);
}
