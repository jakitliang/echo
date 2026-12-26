/*!
 * @brief Inference scheduling and resident model lifecycle.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <stdexcept>
#include <utility>

#include "echo/inference/generation.hpp"
#include "../internal/server_log.hpp"

namespace Echo::Inference {
    namespace {
        constexpr std::size_t generationLimit = 4; // Includes the active generation.
    }

    GenerationWorker::GenerationWorker(BackendLoader loadBackend, const ModelSpec &initial,
                                       const NpuContextPlan &plan, std::vector<ModelSpec> models)
        : loadBackend(loadBackend), backend(loadBackend(initial, plan)), models(std::move(models)),
          activeModel(initial.Id), activePlan(plan) {
        if (!backend) throw std::runtime_error("A real generation backend is required");
        thread = std::thread([this] { run(); });
    }

    GenerationWorker::~GenerationWorker() {
        RequestStop();
        Join();
    }

    bool GenerationWorker::Submit(GenerationJob job) {
        std::lock_guard<std::mutex> lock(mutex);
        if (stopping || !ready.load() || outstanding >= generationLimit) return false;
        queue.push_back(std::move(job));
        ++outstanding;
        Internal::logEvent(queue.back().Id, "queued");
        wake.notify_one();
        return true;
    }

    void GenerationWorker::RequestStop() {
        std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
        ready.store(false);
        if (active) active->store(true);
        for (auto &job : queue) {
            job.Cancelled->store(true);
            Internal::logEvent(job.Id, "cancelled");
        }
        outstanding -= queue.size();
        queue.clear();
        wake.notify_one();
    }

    void GenerationWorker::Join() {
        if (thread.joinable()) thread.join();
    }

    bool GenerationWorker::IsReady() const {
        return ready.load() && resident.load();
    }

    const std::vector<ModelSpec> &GenerationWorker::Models() const {
        return models;
    }

    bool GenerationWorker::useModel(const GenerationJob &job) {
        const auto &model = *job.Model;
        const auto failed = lastFailedPlan.find(model.Id);
        if (failed != lastFailedPlan.end() && failed->second == job.Plan) return false;
        if (backend && activeModel == model.Id && activePlan == job.Plan) return true;

        // Never hold two NPU pipelines resident at once.
        resident.store(false);
        backend.reset();
        activeModel.clear();
        try {
            std::cerr << "[echo] loading model " << model.Id << " num_ctx=" << *job.Request.NumCtx
                      << '\n';
            backend = loadBackend(model, job.Plan);
            activeModel = model.Id;
            activePlan = job.Plan;
            resident.store(true);
            return true;
        } catch (const std::exception &error) {
            std::cerr << "[echo] model load failed " << model.Id
                      << " num_ctx=" << *job.Request.NumCtx << ": " << error.what() << '\n';
            lastFailedPlan.insert_or_assign(model.Id, job.Plan);
            return false;
        }
    }

    void GenerationWorker::generate(const GenerationJob &job) {
        Internal::logEvent(job.Id, "generating");
        job.Begin();
        InferenceResult result;
        try {
            result = backend->Generate(job.Request, *job.Cancelled, job.Token);
        } catch (const std::invalid_argument &) {
            job.Fail(GenerationFailure::InvalidRequest);
            return;
        } catch (const std::exception &error) {
            std::cerr << "[echo] " << job.Id << " backend exception model=" << job.Model->Id << ": "
                      << error.what() << '\n';
            ready.store(false);
            job.Fail(GenerationFailure::BackendFailure);
            return;
        } catch (...) {
            ready.store(false);
            std::cerr << "[echo] " << job.Id << " unknown backend exception model=" << job.Model->Id
                      << '\n';
            job.Fail(GenerationFailure::UnknownBackendFailure);
            return;
        }
        job.Complete(std::move(result));
    }

    void GenerationWorker::run() {
        for (;;) {
            GenerationJob job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [this] { return stopping || !queue.empty(); });
                if (stopping) return;
                job = std::move(queue.front());
                queue.pop_front();
                active = job.Cancelled;
            }
            try {
                if (job.Cancelled->load()) {
                    Internal::logEvent(job.Id, "cancelled");
                } else if (!ready.load()) {
                    job.Fail(GenerationFailure::Unavailable);
                    Internal::logEvent(job.Id, "error");
                } else if (!useModel(job)) {
                    job.Fail(GenerationFailure::ModelUnavailable);
                    Internal::logEvent(job.Id, "model-unavailable");
                } else if (job.Cancelled->load()) {
                    Internal::logEvent(job.Id, "cancelled");
                } else {
                    generate(job);
                }
            } catch (...) {
                // Callback failures must not escape the generation thread.
                ready.store(false);
                try {
                    job.Fail(GenerationFailure::WorkerFailure);
                } catch (...) {
                    job.Cancelled->store(true);
                }
                Internal::logEvent(job.Id, "error");
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                active.reset();
                --outstanding;
            }
        }
    }
} // namespace Echo::Inference
