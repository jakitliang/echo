/*!
 * @brief Internal server logging helpers.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <iostream>
#include <mutex>
#include <string>

namespace Echo::Internal {
    inline void logEvent(const std::string &id, const char *event) {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        std::cerr << "[echo] " << id << ' ' << event << '\n';
    }
} // namespace Echo::Internal
