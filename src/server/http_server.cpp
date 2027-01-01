/*!
 * @brief HTTP listener and connection admission.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <algorithm>
#include <csignal>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

#include <boost/asio.hpp>

#include "echo/server/http_server.hpp"
#include "session.hpp"
#include "echo/inference/generation.hpp"
#include "../internal/server_log.hpp"

namespace Echo::Server {
    namespace {
        namespace net = boost::asio;
        using boost::system::error_code;
        using Detail::Session;
        using net::ip::tcp;

        constexpr std::size_t connectionLimit = 32;

        struct Listener : std::enable_shared_from_this<Listener> {
            Listener(net::io_context &io, unsigned short port, Inference::GenerationWorker &worker,
                     std::string modelId, const std::vector<std::string> &corsOrigins);
            void Start();
            void Stop();

          private:
            tcp::acceptor acceptor;
            Inference::GenerationWorker &worker;
            const std::string modelId;
            const std::vector<std::string> corsOrigins;
            std::vector<std::weak_ptr<Session>> clients;
        };

        Listener::Listener(net::io_context &io, unsigned short port,
                           Inference::GenerationWorker &worker, std::string modelId,
                           const std::vector<std::string> &corsOrigins)
            : acceptor(io), worker(worker), modelId(std::move(modelId)), corsOrigins(corsOrigins) {
            // Intentionally no configurable bind address, wildcard, or IPv6 fallback.
            const tcp::endpoint endpoint(net::ip::address_v4::loopback(), port);
            acceptor.open(endpoint.protocol());
            acceptor.set_option(net::socket_base::reuse_address(true));
            acceptor.bind(endpoint);
            acceptor.listen(net::socket_base::max_listen_connections);
        }

        void Listener::Start() {
            acceptor.async_accept([self = shared_from_this()](error_code ec, tcp::socket socket) {
                if (!self->acceptor.is_open()) {
                    return;
                }
                if (!ec) {
                    auto &clients = self->clients;
                    clients.erase(std::remove_if(clients.begin(), clients.end(),
                                                 [](const auto &weak) {
                                                     const auto client = weak.lock();
                                                     return !client || !client->IsOpen();
                                                 }),
                                  clients.end());
                    if (clients.size() < connectionLimit) {
                        auto client = std::make_shared<Session>(std::move(socket), self->worker,
                                                                self->modelId, self->corsOrigins);
                        clients.push_back(client);
                        client->Start();
                    } else {
                        error_code ignored;
                        socket.close(ignored);
                    }
                } else {
                    Internal::logEvent("listener", "accept-error");
                }
                self->Start();
            });
        }

        void Listener::Stop() {
            error_code ignored;
            acceptor.close(ignored);
            for (auto &weak : clients) {
                if (auto client = weak.lock()) {
                    client->Close();
                }
            }
            clients.clear();
        }
    } // namespace

    void RunHttpServer(unsigned short port, Inference::GenerationWorker &worker,
                       const std::string &modelId, const std::vector<std::string> &corsOrigins) {
        net::io_context io(1); // Exactly one thread owns all sockets and HTTP state.
        auto server = std::make_shared<Listener>(io, port, worker, modelId, corsOrigins);
        net::signal_set signals(io, SIGINT, SIGTERM);
        signals.async_wait([&](error_code ec, int) {
            if (!ec) {
                Internal::logEvent("server", "shutdown-requested");
                worker.RequestStop();
                server->Stop();
                io.stop();
            }
        });
        server->Start();
        std::cerr << "[echo] ready on http://127.0.0.1:" << port << '\n';
        try {
            io.run();
        } catch (...) {
            worker.RequestStop();
            server->Stop();
            worker.Join();
            throw;
        }
        worker.RequestStop();
        server->Stop();
        worker.Join();
        Internal::logEvent("server", "stopped");
    }
} // namespace Echo::Server
