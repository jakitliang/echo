/*!
 * @brief Interactive terminal chat entry point.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#pragma once

#include "echo/inference/generation.hpp"

namespace Echo::Repl {

    void run(Inference::GenerationWorker &worker, const Inference::ModelSpec &model,
             const Inference::NpuContextPlan &plan);

} // namespace Echo::Repl
