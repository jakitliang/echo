/*!
 * @brief Cancellation signal shared by requests and inference.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <atomic>

namespace Echo::Core {

    // One instance per request. Never reset or share it across requests.
    struct Cancellation final {
        void Cancel() noexcept;
        bool IsCancelled() const noexcept;

      private:
        std::atomic<bool> cancelled{false};
    };

} // namespace Echo::Core