/*!
 * @brief Inference queue and generation service interface.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "echo/inference/model_catalog.hpp"

namespace Echo::Inference {

    enum class GenerationFailure {
        Unavailable,
        ModelUnavailable,
        InvalidRequest,
        BackendFailure,
        UnknownBackendFailure,
        WorkerFailure
    };

    struct GenerationJob {
        std::string Id;
        InferenceRequest Request;
        const ModelSpec *Model;
        NpuContextPlan Plan;
        std::shared_ptr<std::atomic_bool> Cancelled;
        // Callbacks run on the generation thread, never on the I/O loop.
        std::function<void()> Begin;
        TokenCallback Token;
        std::function<void(InferenceResult)> Complete;
        std::function<void(GenerationFailure)> Fail;
    };

    using BackendLoader = std::unique_ptr<InferenceBackend> (*)(const ModelSpec &,
                                                                const NpuContextPlan &);

    struct GenerationWorker {
        GenerationWorker(BackendLoader loadBackend, const ModelSpec &initial,
                         const NpuContextPlan &plan, std::vector<ModelSpec> models);
        ~GenerationWorker();

        bool Submit(GenerationJob job);
        void RequestStop();
        void Join();
        bool IsReady() const;
        const std::vector<ModelSpec> &Models() const;

      private:
        void run();
        void generate(const GenerationJob &job);
        bool useModel(const GenerationJob &job);

        BackendLoader loadBackend;
        std::unique_ptr<InferenceBackend> backend;
        const std::vector<ModelSpec> models;
        std::string activeModel;
        NpuContextPlan activePlan;
        std::map<std::string, NpuContextPlan> lastFailedPlan;
        std::atomic_bool ready{true};
        std::atomic_bool resident{true};
        std::mutex mutex;
        std::condition_variable wake;
        std::deque<GenerationJob> queue;
        std::shared_ptr<std::atomic_bool> active;
        std::size_t outstanding = 0;
        bool stopping = false;
        std::thread thread;
    };

} // namespace Echo::Inference
