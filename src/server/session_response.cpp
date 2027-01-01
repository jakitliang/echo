/*!
 * @brief HTTP and server-sent event response writers.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "session.hpp"
#include "../internal/server_log.hpp"
#include "echo/inference/generation.hpp"

namespace Echo::Server::Detail {
    namespace {
        json apiError(const char *message, const char *type) {
            return {
                {"error",
                 {{"message", message}, {"type", type}, {"param", nullptr}, {"code", nullptr}}}};
        }

        std::string chunk(const std::string &data) {
            std::ostringstream size;
            size << std::hex << data.size();
            return size.str() + "\r\n" + data + "\r\n";
        }
    } // namespace

    bool Session::publish(ChatOutput &output, const std::vector<json> &deltas) {
        for (const auto &part : deltas) {
            if (part.contains("tool_calls") && !part.at("tool_calls").empty()) {
                output.HasTools = true;
            }
            if (!sendDelta(part)) return false;
        }
        return true;
    }

    void Session::onToken(const std::string &text) {
        auto &output = *chatOutput;
        if (Cancelled.load() || output.Error) return;
        // Bound both retained nonstreaming text and buffered parser input.
        if (text.size() > outputLimit - output.RawBytes) {
            output.Error = true;
            Cancelled.store(true);
            return;
        }
        output.RawBytes += text.size();
        try {
            if (streaming) {
                publish(output, Chat::Push(output.Parser, text));
            } else {
                output.Raw += text;
            }
        } catch (const std::exception &error) {
            // Do not let output parsing errors invalidate the SDK pipeline.
            std::cerr << "[echo] " << id << " output exception model=" << modelId
                      << " thinking=" << output.Thinking << ": " << error.what() << '\n';
            output.Error = true;
            Cancelled.store(true);
        } catch (...) {
            output.Error = true;
            Cancelled.store(true);
        }
    }

    void Session::onComplete(Inference::InferenceResult result) {
        auto output = std::move(chatOutput);
        if (output->Error) {
            fail(503, "Generated output could not be processed within server limits.",
                 "server_error");
            Internal::logEvent(id, "error");
            return;
        }
        if (Cancelled.load() || result.FinishReason == "cancelled") {
            Cancelled.store(true);
            abortOutput();
            Internal::logEvent(id, "cancelled");
            return;
        }
        try {
            if (streaming) {
                if (!publish(*output, Chat::Finish(output->Parser))) {
                    Internal::logEvent(id, "cancelled");
                    return;
                }
                const auto reason = output->HasTools && result.FinishReason == "stop"
                                        ? std::string("tool_calls")
                                        : result.FinishReason;
                if (!sendDelta(json::object(), reason) || !endStream()) {
                    Internal::logEvent(id, "cancelled");
                    return;
                }
            } else {
                auto response = Protocol::completeParsed(id, modelId, output->Raw,
                                                         std::move(result), output->Parser);
                if (!sendJson(200, response)) {
                    Internal::logEvent(id, "cancelled");
                    return;
                }
            }
            Internal::logEvent(id, "completed");
        } catch (const std::exception &error) {
            std::cerr << "[echo] " << id << " output finalization exception model=" << modelId
                      << " thinking=" << output->Thinking << ": " << error.what() << '\n';
            fail(503, "Generated output could not be processed.", "server_error");
            Internal::logEvent(id, "error");
        } catch (...) {
            fail(503, "Generated output could not be processed.", "server_error");
            Internal::logEvent(id, "error");
        }
    }

    void Session::unavailable() {
        fail(503, "Generation backend is unavailable or its queue is full.", "server_error");
    }

    void Session::onGenerationFailure(Inference::GenerationFailure failure) {
        auto output = std::move(chatOutput);
        switch (failure) {
        case Inference::GenerationFailure::Unavailable:
            unavailable();
            return;
        case Inference::GenerationFailure::ModelUnavailable:
            fail(503,
                 "Selected model could not be loaded on NPU; see server log. No fallback was used.",
                 "server_error");
            return;
        case Inference::GenerationFailure::WorkerFailure:
            if (Cancelled.load()) {
                abortOutput();
            } else {
                fail(503, "Generation could not be completed; restart the server.", "server_error");
            }
            return;
        case Inference::GenerationFailure::InvalidRequest:
        case Inference::GenerationFailure::BackendFailure:
        case Inference::GenerationFailure::UnknownBackendFailure:
            const bool disconnected = Cancelled.load() && !(output && output->Error);
            if (disconnected) {
                abortOutput();
            } else if (failure == Inference::GenerationFailure::InvalidRequest) {
                fail(400, "Request exceeds or violates backend constraints.",
                     "invalid_request_error");
            } else {
                fail(503, "Generation backend failed; restart the server.", "server_error");
            }
            Internal::logEvent(
                id, disconnected && failure != Inference::GenerationFailure::UnknownBackendFailure
                        ? "cancelled"
                        : "error");
        }
    }

    bool Session::sendJson(unsigned status, const json &body) {
        const auto text = body.dump();
        const auto reason = http::obsolete_reason(static_cast<http::status>(status));
        std::string wire = "HTTP/1.1 " + std::to_string(status) + " " +
                           std::string(reason.data(), reason.size()) +
                           "\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: " +
                           std::to_string(text.size()) + "\r\nConnection: close\r\n" +
                           corsHeaders + "\r\n" + text;
        if (wire.size() > outputLimit) {
            // Before headers: the generation caller turns this into a small
            // valid JSON error rather than silently dropping a large response.
            throw std::length_error("Serialized response exceeds output limit");
        }
        return enqueue(std::move(wire), true);
    }

    void Session::sendPreflight(http::verb method) {
        const auto name = http::to_string(method);
        enqueue("HTTP/1.1 204 No Content\r\nConnection: close\r\n"
                "Vary: Access-Control-Request-Method\r\nAccess-Control-Allow-Methods: " +
                    std::string(name.data(), name.size()) +
                    "\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\n" +
                    corsHeaders + "\r\n", true);
    }

    bool Session::startStream() {
        if (headersSent) {
            return true;
        }
        // Delay SSE headers until the first delta or successful empty result, so
        // backend validation failures before generation still have an HTTP code.
        if (!enqueue("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n"
                     "Connection: close\r\nX-Accel-Buffering: no\r\n" + corsHeaders + "\r\n")) {
            return false;
        }
        headersSent = true;
        return enqueue(chunk(
            "data: " + Protocol::delta(id, modelId, json{{"role", "assistant"}}).dump() + "\n\n"));
    }

    bool Session::sendDelta(const json &part, const json &reason) {
        if (Cancelled.load() || !startStream()) {
            return false;
        }
        return enqueue(
            chunk("data: " + Protocol::delta(id, modelId, part, reason).dump() + "\n\n"));
    }

    bool Session::endStream() {
        return enqueue(chunk("data: [DONE]\n\n") + "0\r\n\r\n", true);
    }

    void Session::fail(unsigned status, const char *message, const char *type) {
        const auto body = apiError(message, type);
        if (headersSent) {
            if (enqueue(chunk("data: " + body.dump() + "\n\n"))) {
                endStream();
            }
        } else {
            sendJson(status, body);
        }
    }
} // namespace Echo::Server::Detail
