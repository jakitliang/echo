/*!
 * @brief Normalized chat requests and generation results.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace Echo::Core {

    struct RequestError final : std::runtime_error {
        explicit RequestError(const std::string &message);
    };

    struct Message {
        std::string Role;
        std::string Content;
    };

    // Raw options are local to the current request, never read from a previous one.
    struct RequestOptions {
        std::optional<bool> Thinking;
        std::optional<std::size_t> MaxOutputTokens;
        std::optional<double> Temperature;
        bool Stream = false;
    };

    struct GenerationRequest {
        std::string Model;
        std::vector<Message> Messages;
        bool Thinking = false;
        bool Stream = false;
        std::size_t MaxOutputTokens = 512;
        double Temperature = 0.0;
    };

    GenerationRequest makeRequest(std::string model, std::vector<Message> messages,
                                  const RequestOptions &options);

} // namespace Echo::Core