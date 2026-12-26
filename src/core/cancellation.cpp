/*!
 * @brief Request cancellation implementation.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include "echo/core/cancellation.hpp"

namespace Echo::Core {

    void Cancellation::Cancel() noexcept {
        cancelled.store(true, std::memory_order_release);
    }

    bool Cancellation::IsCancelled() const noexcept {
        return cancelled.load(std::memory_order_acquire);
    }

} // namespace Echo::Core