/*!
 * @brief Tests for core and inference behavior.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "echo/core/backend.hpp"

namespace {

    void require(bool condition, const char *message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    template <typename Function> void rejects(Function function) {
        try {
            function();
        } catch (const Echo::Core::RequestError &) {
            return;
        }
        throw std::runtime_error("invalid request was accepted");
    }

    void test_request_isolation() {
        const std::vector<Echo::Core::Message> history{{"user", "Hello"}};
        Echo::Core::RequestOptions enabled;
        enabled.Thinking = true;
        enabled.MaxOutputTokens = 42;
        enabled.Temperature = 0.8;
        enabled.Stream = true;
        const auto first = Echo::Core::makeRequest("test-model", history, enabled);
        require(first.Thinking && first.Stream, "explicit options lost");

        Echo::Core::RequestOptions disabled;
        disabled.Thinking = false;
        const auto second = Echo::Core::makeRequest("test-model", history, disabled);
        require(!second.Thinking && !second.Stream, "enabled state leaked into next request");
        require(second.MaxOutputTokens == 512 && second.Temperature == 0.0,
                "sampling options leaked into next request");

        const auto third = Echo::Core::makeRequest("test-model", history, {});
        require(!third.Thinking, "missing option inherited previous thinking state");
        const auto fourth = Echo::Core::makeRequest("test-model", history, enabled);
        require(fourth.Thinking, "on/off/on request sequence failed");
        require(history.size() == 1 && history.front().Content == "Hello", "history mutated");
    }

    void test_limits() {
        const std::vector<Echo::Core::Message> history{{"user", "Hello"}};
        rejects([&] { Echo::Core::makeRequest("", history, {}); });
        rejects([&] { Echo::Core::makeRequest("model", {}, {}); });
        rejects([&] { Echo::Core::makeRequest("model", {{"tool", "unsupported"}}, {}); });
        for (const auto limit : {std::size_t{0}, std::size_t{32769}}) {
            Echo::Core::RequestOptions options;
            options.MaxOutputTokens = limit;
            rejects([&] { Echo::Core::makeRequest("model", history, options); });
        }
        Echo::Core::RequestOptions options;
        options.Temperature = std::numeric_limits<double>::quiet_NaN();
        rejects([&] { Echo::Core::makeRequest("model", history, options); });
    }

    void test_cancellation_isolation() {
        Echo::Core::Cancellation first;
        Echo::Core::Cancellation second;
        require(!first.IsCancelled() && !second.IsCancelled(), "cancelled by default");
        first.Cancel();
        first.Cancel();
        require(first.IsCancelled(), "cancellation was lost");
        require(!second.IsCancelled(), "cancellation leaked across requests");
    }

} // namespace

int main() {
    try {
        test_request_isolation();
        test_limits();
        test_cancellation_isolation();
        std::cout << "Core request/cancellation tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}