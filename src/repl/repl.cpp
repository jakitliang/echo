/*!
 * @brief Interactive chat over the resident inference worker.
 * @author Jakit
 * @date 2026/12/27
 * @copyright
 * Copyright (c) 2026 Jakit. All rights reserved.
 */

#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <variant>

#include "repl.hpp"
#include "terminal.hpp"

namespace Echo::Repl {

    namespace {
        using namespace Inference;
        using TurnResult = std::variant<InferenceResult, GenerationFailure>;

        void displayText(const std::string &text) {
            std::string visible;
            for (const unsigned char c : text) {
                if ((c >= 0x20 && c != 0x7f) || c == '\n' || c == '\t')
                    visible += static_cast<char>(c);
            }
            write(visible);
        }

        struct Turn {
            explicit Turn(Chat::SelectedDecoder decoder) : Parser(std::move(decoder)) {}

            void Display(const std::vector<json> &parts) {
                for (const auto &part : parts) {
                    if (part.contains("reasoning_content")) {
                        if (!reasoning) write("[thinking]\n");
                        reasoning = true;
                        displayText(part.at("reasoning_content").get_ref<const std::string &>());
                    } else if (part.contains("content")) {
                        if (reasoning) write("\n[answer]\n");
                        reasoning = false;
                        const auto &text = part.at("content").get_ref<const std::string &>();
                        displayText(text);
                        Answer += text;
                    }
                }
            }

            Chat::SelectedDecoder Parser;
            std::string Answer;
            std::promise<TurnResult> Done;
            std::atomic_bool Begun{false};
          private:
            bool reasoning = false;
        };

        void chatTurn(GenerationWorker &worker, const ModelSpec &model, const NpuContextPlan &plan,
                      json &history, const std::string &line) {
            InferenceRequest request;
            request.Messages = history;
            request.Messages.push_back({{"role", "user"}, {"content", line}});
            request.NumCtx = model.DefaultContext;
            model.PrepareChat(request);
            const auto turn = std::make_shared<Turn>(model.CreateDecoder(request));
            auto done = turn->Done.get_future();
            const auto cancelled = std::make_shared<std::atomic_bool>(false);
            const TurnInterrupt interrupt;
            if (!worker.Submit({
                    "repl", std::move(request), &model, plan, cancelled,
                    [turn] { turn->Begun.store(true); },
                    [turn, cancelled](const std::string &text) {
                        if (!cancelled->load()) turn->Display(Chat::Push(turn->Parser, text));
                    },
                    [turn](InferenceResult result) { turn->Done.set_value(std::move(result)); },
                    [turn](GenerationFailure error) { turn->Done.set_value(error); }}))
                throw std::runtime_error("Generation worker is unavailable");

            while (done.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready) {
                // A job cancelled before Begin is skipped by the worker without a callback.
                if (interrupt.Requested() && turn->Begun.load()) cancelled->store(true);
            }
            const auto result = done.get();
            if (const auto *failure = std::get_if<GenerationFailure>(&result)) {
                if (*failure != GenerationFailure::InvalidRequest)
                    throw std::runtime_error("Generation failed; restart elm run");
                std::cerr << "[echo] Input exceeds or violates model constraints. "
                             "Try a shorter message or /clear.\n";
                return;
            }
            const auto &generation = std::get<InferenceResult>(result);
            if (interrupt.Requested() || generation.FinishReason == "cancelled") {
                write("\n[Cancelled]\n");
                return;
            }
            turn->Display(Chat::Finish(turn->Parser));
            write(generation.FinishReason == "length" ? "\n[Context limit reached]\n" : "\n");
            history.push_back({{"role", "user"}, {"content", line}});
            history.push_back({{"role", "assistant"}, {"content", std::move(turn->Answer)}});
        }
    } // namespace

    void run(Inference::GenerationWorker &worker, const Inference::ModelSpec &model,
             const Inference::NpuContextPlan &plan) {
        auto history = Inference::json::array();
        write("Chatting with " + model.Id + ". Type /? for help.\n");
        for (std::string line;;) {
            write(">>> ");
            if (!readLine(line)) {
                write("\n");
                return;
            }
            const auto first = line.find_first_not_of(" \t");
            if (first == std::string::npos) continue;
            const auto command = line.substr(first, line.find_last_not_of(" \t") - first + 1);
            if (command == "/bye" || command == "/exit") return;
            if (command == "/clear") {
                history.clear();
                write("Conversation cleared.\n");
            } else if (command == "/?" || command == "/help") {
                write("/clear  Clear the conversation\n"
                      "/bye    Exit (also /exit or EOF)\n"
                      "/?      Show this help\n"
                      "Ctrl+C during generation cancels the current reply.\n");
            } else {
                chatTurn(worker, model, plan, history, line);
            }
        }
    }

} // namespace Echo::Repl
