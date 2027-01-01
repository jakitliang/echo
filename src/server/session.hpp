/*!
 * @brief Per-connection HTTP session declaration.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>

#include "echo/protocol/protocol.hpp"

namespace Echo::Inference {
    struct GenerationWorker;
    enum class GenerationFailure;
} // namespace Echo::Inference

namespace Echo::Server::Detail {
    namespace net = boost::asio;
    namespace beast = boost::beast;
    namespace http = beast::http;
    using tcp = net::ip::tcp;
    using json = nlohmann::json;
    using error_code = boost::system::error_code;

    struct Session : std::enable_shared_from_this<Session> {
        Session(tcp::socket socket, Inference::GenerationWorker &worker, std::string modelId,
                const std::vector<std::string> &corsOrigins);
        void Start();
        const std::string &Id() const;
        bool IsOpen() const;

        // Only the I/O thread closes the socket.
        void Close();

        std::atomic_bool Cancelled{false};

      private:
        static constexpr std::size_t bodyLimit = 1024 * 1024;
        static constexpr std::size_t outputLimit = 1024 * 1024;
        static constexpr auto socketTimeout = std::chrono::seconds(30);

        struct ChatOutput {
            Chat::SelectedDecoder Parser;
            bool Thinking;
            std::string Raw;
            std::size_t RawBytes = 0;
            bool Error = false;
            bool HasTools = false;
        };

        void onRead(error_code ec);
        void prepareCors(const http::request<http::string_body> &request);
        void sendPreflight(http::verb method);
        void monitorDisconnect();
        bool enqueue(std::string bytes, bool last = false);
        void drain();
        void abortOutput();

        bool publish(ChatOutput &output, const std::vector<json> &deltas);
        void onToken(const std::string &text);
        void onComplete(Inference::InferenceResult result);
        void unavailable();
        void onGenerationFailure(Inference::GenerationFailure failure);
        bool sendJson(unsigned status, const json &body);
        bool startStream();
        bool sendDelta(const json &part, const json &reason = nullptr);
        bool endStream();
        void fail(unsigned status, const char *message, const char *type);

        beast::tcp_stream stream;
        beast::flat_buffer input{bodyLimit + 16 * 1024};
        http::request_parser<http::string_body> parser;
        Inference::GenerationWorker &worker;
        const std::vector<std::string> corsOrigins;
        std::string corsHeaders;
        bool corsAllowed = false;
        std::string modelId; // Set by I/O before queue publication, then immutable.
        std::string id;
        bool streaming = false;                 // Written before job publication; then worker-only.
        std::unique_ptr<ChatOutput> chatOutput; // Worker-thread response state.
        bool headersSent = false;               // Worker-only after job publication.
        bool closed = false;                    // I/O-thread-only.
        std::mutex outputMutex;
        std::deque<std::shared_ptr<std::string>> outputQueue;
        std::size_t pendingBytes = 0;
        bool pumping = false;
        bool sealed = false;
        bool outputClosed = false;
    };
} // namespace Echo::Server::Detail
