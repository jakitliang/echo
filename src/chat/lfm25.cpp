/*!
 * @brief LFM2.5 chat encoder and decoder implementation.
 * @author Jakit
 * @date 2027/01/01
 * @copyright
 * Copyright (c) 2027 Jakit. All rights reserved.
 */

#include "echo/chat/lfm25.hpp"
#include "decoder.inl"

namespace Echo::Chat {
    namespace {
        [[noreturn]] void invalidCall() {
            throw std::invalid_argument("Invalid generated LFM2.5 tool call");
        }

        struct ToolParser {
            explicit ToolParser(std::string_view payload) : input(payload) {}
            json Parse(const json &tools);

          private:
            void skipSpace();
            bool consume(char symbol);
            void expect(char symbol);
            std::string readName();
            std::string readString();
            json readValue(size_t depth);
            json readObject(char end, size_t depth);

            std::string_view input;
        };

        void ToolParser::skipSpace() {
            const auto start = input.find_first_not_of(" \t\r\n");
            input.remove_prefix(start == input.npos ? input.size() : start);
        }

        bool ToolParser::consume(char symbol) {
            skipSpace();
            if (input.empty() || input.front() != symbol) return false;
            input.remove_prefix(1);
            return true;
        }

        void ToolParser::expect(char symbol) {
            if (!consume(symbol)) invalidCall();
        }

        std::string ToolParser::readName() {
            skipSpace();
            constexpr std::string_view letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
            constexpr std::string_view digits = "0123456789-";
            if (input.empty() || letters.find(input.front()) == letters.npos) invalidCall();
            size_t end = 1;
            while (end < input.size() && (letters.find(input[end]) != letters.npos ||
                                          digits.find(input[end]) != digits.npos))
                ++end;
            const std::string name(input.substr(0, end));
            input.remove_prefix(end);
            return name;
        }

        std::string ToolParser::readString() {
            skipSpace();
            if (input.empty() || (input.front() != '\'' && input.front() != '"')) invalidCall();
            const char quote = input.front();
            input.remove_prefix(1);
            // Convert single-quoted template strings to JSON without evaluating expressions.
            std::string encoded = "\"";
            while (!input.empty()) {
                const char ch = input.front();
                input.remove_prefix(1);
                if (ch == quote) {
                    encoded += '"';
                    auto value = json::parse(encoded, nullptr, false);
                    if (!value.is_string()) invalidCall();
                    return value.get<std::string>();
                }
                if (ch == '\\') {
                    if (input.empty()) invalidCall();
                    const char escaped = input.front();
                    input.remove_prefix(1);
                    if (escaped != '\'' || quote != '\'') encoded += '\\';
                    encoded += escaped;
                } else {
                    if (ch == '"') encoded += '\\';
                    encoded += ch;
                }
            }
            invalidCall();
        }

        json ToolParser::readObject(char end, size_t depth) {
            auto object = json::object();
            if (consume(end)) return object;
            do {
                const auto key = end == ')' ? readName() : readString();
                expect(end == ')' ? '=' : ':');
                if (object.contains(key)) invalidCall();
                object[key] = readValue(depth + 1);
            } while (consume(','));
            expect(end);
            return object;
        }

        json ToolParser::readValue(size_t depth) {
            if (depth > 32) invalidCall();
            skipSpace();
            if (input.empty()) invalidCall();
            if (input.front() == '\'' || input.front() == '"') return readString();
            if (consume('{')) return readObject('}', depth);
            if (consume('[')) {
                auto array = json::array();
                if (consume(']')) return array;
                do {
                    array.push_back(readValue(depth + 1));
                } while (consume(','));
                expect(']');
                return array;
            }
            const auto atom = input.substr(0, input.find_first_of(" \t\r\n,)]}"));
            if (atom.empty()) invalidCall();
            input.remove_prefix(atom.size());
            if (atom == "True") return true;
            if (atom == "False") return false;
            if (atom == "None") return nullptr;
            auto value = json::parse(atom, nullptr, false);
            if (value.is_discarded()) invalidCall();
            return value;
        }

        json ToolParser::Parse(const json &tools) {
            expect('[');
            auto calls = json::array();
            do {
                const auto name = readName();
                if (std::none_of(tools.begin(), tools.end(), [&](const json &tool) {
                        return tool.at("name") == name;
                    }))
                    throw std::invalid_argument("LFM2.5 called an undeclared tool");
                expect('(');
                calls.push_back({{"name", name}, {"arguments", readObject(')', 0)}});
            } while (consume(','));
            expect(']');
            skipSpace();
            if (!input.empty()) invalidCall();
            return calls;
        }
    } // namespace

    void LFM25Encoder::Prepare(Inference::InferenceRequest &request, Capabilities capabilities) const {
        Encoder::Prepare(request, capabilities);
        normalizeToolHistory(request);
        for (auto &tool : request.Tools) {
            auto function = std::move(tool.at("function"));
            tool = std::move(function);
        }
    }

    void LFM25ReasoningEncoder::Prepare(Inference::InferenceRequest &request,
                                        Capabilities capabilities) const {
        LFM25Encoder::Prepare(request, capabilities);
        if (request.ThinkingExplicit && !request.Thinking) {
            request.AdaptRenderedPrompt = [](std::string &prompt) {
                constexpr std::string_view open = "<think>";
                if (prompt.size() < open.size() ||
                    prompt.compare(prompt.size() - open.size(), open.size(), open) != 0)
                    throw std::runtime_error("Expected LFM2.5 generation prompt to end in <think>");
                // The native template always opens a thought; complete it before generation.
                prompt += "\n</think>\n";
            };
        }
    }

    std::vector<json> LFM25Decoder::Push(const std::string &text) {
        return decodeOutput(text, false);
    }

    std::vector<json> LFM25Decoder::Finish() {
        return decodeOutput({}, true);
    }

    std::vector<json> LFM25Decoder::decodeOutput(const std::string &text, bool final) {
        return decode(text, final, [this](std::string_view payload) {
            return ToolParser(payload).Parse(Tools());
        }, {"<|tool_call_start|>", "<|tool_call_end|>", false});
    }
} // namespace Echo::Chat
