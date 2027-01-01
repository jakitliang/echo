/*!
 * @brief HTTP session I/O and request dispatch.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <boost/asio.hpp>

#include "session.hpp"
#include "../internal/server_log.hpp"
#include "echo/inference/generation.hpp"

namespace Echo::Server::Detail {
    namespace {
        std::string nextId() {
            static const auto epoch = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::system_clock::now().time_since_epoch())
                                          .count();
            static std::atomic_uint64_t sequence{0};
            return "chatcmpl-" + std::to_string(epoch) + "-" + std::to_string(++sequence);
        }
    } // namespace

    Session::Session(tcp::socket socket, Inference::GenerationWorker &worker, std::string modelId,
                     const std::vector<std::string> &corsOrigins)
        : stream(std::move(socket)), worker(worker), corsOrigins(corsOrigins),
          corsHeaders(corsOrigins.empty() ? "" : "Vary: Origin\r\n"), modelId(std::move(modelId)) {
        parser.body_limit(bodyLimit);
        parser.header_limit(16 * 1024);
    }

    void Session::Start() {
        // The disconnect monitor uses a nonblocking, one-byte MSG_PEEK after
        // readiness. Never allow a readiness race to block the single I/O thread.
        error_code ec;
        stream.socket().non_blocking(true, ec);
        if (ec) {
            Close();
            return;
        }
        stream.expires_after(socketTimeout);
        http::async_read(
            stream, input, parser,
            [self = shared_from_this()](error_code error, std::size_t) { self->onRead(error); });
    }

    const std::string &Session::Id() const {
        return id;
    }

    bool Session::IsOpen() const {
        return !closed;
    }

    void Session::Close() {
        // An in-flight write still owns its buffer after the queue is cleared.
        if (closed) {
            return;
        }
        closed = true;
        Cancelled.store(true);
        {
            std::lock_guard<std::mutex> lock(outputMutex);
            outputClosed = true;
            outputQueue.clear();
            pendingBytes = 0;
        }
        error_code ignored;
        stream.socket().cancel(ignored);
        stream.socket().shutdown(tcp::socket::shutdown_both, ignored);
        stream.socket().close(ignored);
    }

    void Session::prepareCors(const http::request<http::string_body> &request) {
        if (corsOrigins.empty() || request.count(http::field::origin) != 1) return;
        const auto origin = request[http::field::origin];
        if (origin.empty()) return;
        const auto allowed = std::find_if(corsOrigins.begin(), corsOrigins.end(),
                                         [origin](const std::string &entry) {
                                             return entry == "*" || origin == entry;
                                         });
        if (allowed == corsOrigins.end()) return;
        corsAllowed = true;
        corsHeaders += "Access-Control-Allow-Origin: " + *allowed + "\r\n";
    }

    void Session::onRead(error_code ec) {
        const auto &request = parser.get();
        if (parser.is_header_done()) prepareCors(request);
        if (ec) {
            if (ec == http::error::body_limit || ec == http::error::header_limit ||
                (ec.category() == http::make_error_code(http::error::bad_method).category() &&
                 ec != http::error::end_of_stream && ec != http::error::partial_message)) {
                fail(400, "Invalid HTTP request or request exceeds server limits.",
                     "invalid_request_error");
            } else {
                Close();
            }
            return;
        }
        stream.expires_never();
        if (request.version() != 11 || input.size() != 0) {
            fail(400, "Use HTTP/1.1 with one request per connection; no pipelining.",
                 "invalid_request_error");
            return;
        }
        const auto target = request.target();
        const auto method = target == "/health" || target == "/v1/models" ? http::verb::get
                          : target == "/v1/chat/completions" ? http::verb::post
                                                            : http::verb::unknown;
        if (!corsOrigins.empty() && method != http::verb::unknown &&
            request.method() == http::verb::options &&
            request.count(http::field::access_control_request_method) == 1) {
            if (!corsAllowed || request[http::field::access_control_request_method] !=
                                    http::to_string(method)) {
                fail(403, "CORS preflight denied.", "invalid_request_error");
            } else {
                sendPreflight(method);
            }
            return;
        }
        if (method == http::verb::unknown || request.method() != method) {
            fail(404, "Unknown endpoint.", "invalid_request_error");
            return;
        }
        if (target == "/health") {
            const bool ready = worker.IsReady();
            sendJson(ready ? 200 : 503, {{"status", ready ? "ready" : "unavailable"}});
            return;
        }
        if (target == "/v1/models") {
            auto models = json::array();
            for (const auto &model : worker.Models()) {
                models.push_back(Inference::modelSpecToJson(model));
            }
            sendJson(200, {{"object", "list"}, {"data", std::move(models)}});
            return;
        }
        id = nextId();
        Inference::InferenceRequest normalized;
        const Inference::ModelSpec *model = nullptr;
        Inference::NpuContextPlan plan{};
        try {
            const auto body = json::parse(request.body());
            const auto selected = body.value("model", modelId);
            const auto &models = worker.Models();
            const auto match = std::find_if(models.begin(), models.end(), [&](const auto &entry) {
                return entry.Id == selected;
            });
            if (match == models.end()) {
                throw std::invalid_argument("Unknown model");
            }
            model = &*match;
            modelId = selected;
            normalized = Protocol::parseRequest(body, modelId);
            model->PrepareChat(normalized);
            normalized.NumCtx = normalized.NumCtx.value_or(model->DefaultContext);
            plan = model->PlanFor(*normalized.NumCtx);
            if (normalized.MaxTokens && *normalized.MaxTokens > *normalized.NumCtx) {
                throw std::invalid_argument("Output limit exceeds num_ctx");
            }
            if (body.contains("stream") && !body.at("stream").is_boolean()) {
                throw std::invalid_argument("stream must be boolean");
            }
            streaming = body.value("stream", false);
        } catch (const std::invalid_argument &error) {
            fail(400, error.what(), "invalid_request_error");
            Internal::logEvent(id, "error");
            return;
        } catch (const std::exception &) {
            fail(400, "Invalid chat completion request.", "invalid_request_error");
            Internal::logEvent(id, "error");
            return;
        }
        auto self = shared_from_this();
        auto outputParser = model->CreateDecoder(normalized);
        const bool thinking = normalized.Thinking;
        if (!worker.Submit({
                id,
                std::move(normalized),
                model,
                plan,
                std::shared_ptr<std::atomic_bool>(self, &Cancelled),
                [self, outputParser = std::move(outputParser), thinking]() mutable {
                    self->chatOutput = std::make_unique<ChatOutput>(ChatOutput{
                        std::move(outputParser), thinking, {}});
                },
                [self](const std::string &text) { self->onToken(text); },
                [self](Inference::InferenceResult result) { self->onComplete(std::move(result)); },
                [self](Inference::GenerationFailure failure) {
                    self->onGenerationFailure(failure);
                },
            })) {
            unavailable();
            Internal::logEvent(id, "error");
            return;
        }
        monitorDisconnect();
    }

    void Session::monitorDisconnect() {
        // Peek without consuming bytes during generation. Unexpected inbound bytes
        // indicate unsupported pipelining and cancel the request.
        stream.socket().async_wait(tcp::socket::wait_read, [self =
                                                                shared_from_this()](error_code ec) {
            if (self->closed) {
                return;
            }
            if (ec) {
                self->Close();
                return;
            }
            char byte = 0;
            error_code peekError;
            const auto count = self->stream.socket().receive(net::buffer(&byte, 1),
                                                             tcp::socket::message_peek, peekError);
            if (peekError == net::error::would_block || peekError == net::error::try_again) {
                self->monitorDisconnect();
                return;
            }
            if (count != 0) {
                Internal::logEvent(self->id, "pipelining-rejected");
            } else {
                Internal::logEvent(self->id, "client-disconnected");
            }
            self->Close(); // EOF, reset, another request, or any other error.
        });
    }

    // Bound all unsent bytes, including posted and in-flight data.
    bool Session::enqueue(std::string bytes, bool last) {
        auto data = std::make_shared<std::string>(std::move(bytes));
        bool schedule = false;
        bool overflow = false;
        {
            std::lock_guard<std::mutex> lock(outputMutex);
            if (outputClosed || sealed) {
                return false;
            }
            if (data->size() > outputLimit - pendingBytes) {
                outputClosed = true;
                Cancelled.store(true);
                overflow = true;
            } else {
                pendingBytes += data->size();
                outputQueue.push_back(std::move(data));
                sealed = last;
                if (!pumping) {
                    pumping = true;
                    schedule = true;
                }
            }
        }
        if (overflow) {
            Internal::logEvent(id, "output-backpressure-cancelled");
            abortOutput();
            return false;
        }
        if (schedule) {
            net::post(stream.get_executor(), [self = shared_from_this()] { self->drain(); });
        }
        return true;
    }

    void Session::drain() {
        if (closed) {
            return;
        }
        std::shared_ptr<std::string> bytes;
        bool finished = false;
        {
            std::lock_guard<std::mutex> lock(outputMutex);
            if (!outputQueue.empty()) {
                bytes = outputQueue.front();
            } else {
                pumping = false;
                finished = sealed;
            }
        }
        if (!bytes) {
            if (finished) {
                Close();
            }
            return;
        }
        stream.expires_after(socketTimeout);
        net::async_write(stream, net::buffer(*bytes),
                         [self = shared_from_this(), bytes](error_code ec, std::size_t) {
                             if (self->closed) {
                                 return;
                             }
                             if (ec) {
                                 self->Close();
                                 return;
                             }
                             {
                                 std::lock_guard<std::mutex> lock(self->outputMutex);
                                 self->pendingBytes -= bytes->size();
                                 self->outputQueue.pop_front();
                             }
                             self->drain();
                         });
    }

    void Session::abortOutput() {
        Cancelled.store(true);
        net::post(stream.get_executor(), [self = shared_from_this()] { self->Close(); });
    }
} // namespace Echo::Server::Detail
