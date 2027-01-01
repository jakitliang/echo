/*!
 * @brief HTTP server interface.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include <string>
#include <vector>

namespace Echo::Inference {
    struct GenerationWorker;
} // namespace Echo::Inference

namespace Echo::Server {
    void RunHttpServer(unsigned short port, Inference::GenerationWorker &worker,
                       const std::string &modelId, const std::vector<std::string> &corsOrigins);
} // namespace Echo::Server
