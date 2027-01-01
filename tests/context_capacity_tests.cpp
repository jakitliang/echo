/*!
 * @brief Tests for context budgets and boundary conditions.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <iostream>
#include <limits>
#include <stdexcept>

#include "echo/inference/backend.hpp"

namespace {
    void require(bool condition) {
        if (!condition) throw std::runtime_error("Context capacity assertion failed");
    }
    template <typename F> void rejects(F function) {
        try {
            function();
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error("Invalid context capacity accepted");
    }
} // namespace

int main() {
    Echo::Inference::InferenceRequest request;
    request.NumCtx = 8191;
    request.MaxTokens = 1;
    Echo::Inference::validateContextLimit(request, 8190, 8192, 8191);
    rejects([&] { Echo::Inference::validateContextLimit(request, 8191, 8192, 8191); });
    // Physical padding must not expand the user's request quota.
    request.NumCtx = 8000;
    rejects([&] { Echo::Inference::validateContextLimit(request, 8000, 8192, 8191); });
    request.NumCtx = 8192;
    rejects([&] { Echo::Inference::validateContextLimit(request, 1, 8192, 8191); });

    request.NumCtx.reset();
    request.MaxTokens.reset();
    require(Echo::Inference::validateContextLimit(request, 202, 7681, 8192) == 4096);
    require(Echo::Inference::validateContextLimit(request, 1000, 16384, 16383) == 4096);
    request.Thinking = true;
    require(Echo::Inference::validateContextLimit(request, 1000, 16384, 16383) == 4096);
    request.NumCtx = 8000;
    require(Echo::Inference::validateContextLimit(request, 3903, 8192, 8191) == 4096);
    require(Echo::Inference::validateContextLimit(request, 3904, 8192, 8191) == 4096);
    require(Echo::Inference::validateContextLimit(request, 3905, 8192, 8191) == 4095);
    require(Echo::Inference::validateContextLimit(request, 7999, 8192, 8191) == 1);
    rejects([&] { Echo::Inference::validateContextLimit(request, 8000, 8192, 8191); });
    rejects([&] { Echo::Inference::validateContextLimit(request, 8001, 8192, 8191); });
    request.MaxTokens = 7000;
    require(Echo::Inference::validateContextLimit(request, 1000, 8192, 8191) == 7000);
    rejects([&] { Echo::Inference::validateContextLimit(request, 1001, 8192, 8191); });
    request.MaxTokens = 32;
    require(Echo::Inference::validateContextLimit(request, 1000, 8192, 8191) == 32);
    rejects([&] { Echo::Inference::validateContextLimit(request, 7990, 8192, 8191); });
    request.MaxTokens = 0;
    rejects([&] { Echo::Inference::validateContextLimit(request, 1, 8192, 8191); });
    std::cout << "Context bounds and quota tests passed\n";
}