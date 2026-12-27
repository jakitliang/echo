/*!
 * @brief Console input, output and per-turn interrupt handling.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <string>
#include <string_view>

namespace Echo::Repl {

    bool readLine(std::string &line);
    void write(std::string_view text);

    struct TurnInterrupt {
        TurnInterrupt();
        ~TurnInterrupt();
        TurnInterrupt(const TurnInterrupt &) = delete;
        TurnInterrupt &operator=(const TurnInterrupt &) = delete;

        bool Requested() const noexcept;

      private:
#ifndef _WIN32
        void (*previous)(int) = nullptr;
#endif
    };

} // namespace Echo::Repl
