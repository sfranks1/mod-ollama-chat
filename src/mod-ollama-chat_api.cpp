#include "mod-ollama-chat_api.h"
#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat_httpclient.h"
#include "mod-ollama-chat-utilities.h"
#include "Log.h"
#include <sstream>
#include <nlohmann/json.hpp>
#include <fmt/core.h>
#include <thread>
#include <mutex>
#include <queue>
#include <future>

//initialize failure counter
std::atomic<uint32_t> g_ConsecutiveFailures(0);
std::atomic<bool> g_FailurePause(false);
std::chrono::steady_clock::time_point g_FailureTimer = std::chrono::steady_clock::now();

std::string ExtractTextBetweenDoubleQuotes(const std::string& response)
{
    size_t first = response.find('"');
    size_t second = response.find('"', first + 1);
    if (first != std::string::npos && second != std::string::npos) {
        return response.substr(first + 1, second - first - 1);
    }
    return response;
}

// Function to perform the API call.
std::string QueryOllamaAPI(const std::string& prompt)
{

    //Pause handling, skip API call if in pause state to prevent failure feedback loop between bots
    if (g_FailurePause.load())
    {
        //check if pause time has elapsed
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - g_FailureTimer).count();
        if (elapsed >= g_FailurePauseDurationMs)
        {
            //Reset failure counter and unpause
            g_ConsecutiveFailures.store(0);
            g_FailurePause.store(false);
            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] Resuming API calls after failure pause.");
            }
        }
        else
        {
            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] API calls are currently paused due to previous failures.");
            }
            return "";
        }
    }
    

    // Initialize our custom HTTP client
    static OllamaHttpClient httpClient;
    //Track response time so we don't double up on delay
    uint32_t startTimeMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();

    if (!httpClient.IsAvailable())
    {
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] HTTP client not available.");
        }
        return "Hmm... I'm lost in thought.";
    }

    std::string url   = g_OllamaUrl;
    std::string model = g_OllamaModel;

    // Sanitize the prompt to ensure it's valid UTF-8 before creating JSON
    std::string sanitizedPrompt = SanitizeUTF8(prompt);

    nlohmann::json requestData = {
        {"model",  model},
        {"prompt", sanitizedPrompt},
        {"stream", false}
    };

    // Create options object for model parameters
    nlohmann::json options;
    bool hasOptions = false;

    // Only include if set (do not send defaults if user did not set them)
    if (g_OllamaNumPredict > 0) {
        options["num_predict"] = g_OllamaNumPredict;
        hasOptions = true;
    }
    if (g_OllamaTemperature != 0.8f) {
        options["temperature"] = g_OllamaTemperature;
        hasOptions = true;
    }
    if (g_OllamaTopP != 0.95f) {
        options["top_p"] = g_OllamaTopP;
        hasOptions = true;
    }
    if (g_OllamaRepeatPenalty != 1.1f) {
        options["repeat_penalty"] = g_OllamaRepeatPenalty;
        hasOptions = true;
    }
    if (g_OllamaNumCtx > 0) {
        options["num_ctx"] = g_OllamaNumCtx;
        hasOptions = true;
    }
    if (g_OllamaNumThreads > 0) {
        options["num_thread"] = g_OllamaNumThreads;
        hasOptions = true;
        if(g_DebugEnabled) {
            //LOG_INFO("server.loading", "[Ollama Chat] Setting num_thread to: {}", g_OllamaNumThreads);
        }
    } else if(g_DebugEnabled) {
        //LOG_INFO("server.loading", "[Ollama Chat] g_OllamaNumThreads is: {} (not sending num_thread)", g_OllamaNumThreads);
    }
    if (!g_OllamaSeed.empty()) {
        try {
            int seedValue = std::stoi(g_OllamaSeed);
            options["seed"] = seedValue; 
            hasOptions = true;
        } catch (const std::exception& e) {
            if(g_DebugEnabled) {
                LOG_INFO("server.loading", "[Ollama Chat] Invalid seed value: {}", g_OllamaSeed);
            }
        }
    }

    // Add options object if any options were set
    if (hasOptions) {
        requestData["options"] = options;
    }

    // Root-level parameters (these stay at root level)
    if (!g_OllamaStop.empty()) {
        // If comma-separated, convert to array
        std::vector<std::string> stopSeqs;
        std::stringstream ss(g_OllamaStop);
        std::string item;
        while (std::getline(ss, item, ',')) {
            // trim whitespace
            size_t start = item.find_first_not_of(" \t");
            size_t end = item.find_last_not_of(" \t");
            if (start != std::string::npos && end != std::string::npos)
                stopSeqs.push_back(item.substr(start, end - start + 1));
        }
        if (!stopSeqs.empty())
            requestData["stop"] = stopSeqs;
    }
    if (!g_OllamaSystemPrompt.empty())
    {
        // Sanitize system prompt as well
        requestData["system"] = SanitizeUTF8(g_OllamaSystemPrompt);
    }

    if (g_ThinkModeEnableForModule)
    {
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] LLM set to Think mode.");
        }
        requestData["think"] = true;
        requestData["hidethinking"] = true;
    }

    //Add logic to retry with backup model if primary fails
    int retryCount = 0;
    int maxRetries = 1;
    bool success = false;
    bool useBackupModel = false;
    if(g_OllamaModelBackup.empty())
    {
        //No backup model specified, skip retries
        maxRetries = 0;
    }

    std::string requestDataStr;
    std::string responseBuffer;
    std::stringstream ss;
    std::string line;
    std::ostringstream extractedResponse;
    std::string errMsg = "";
    std::string botReply;
    while(retryCount <= maxRetries && !success)
    {
        success = true;
        //On retry, switch to backup model
        if (retryCount == 1)
        {
            useBackupModel = true;
            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] Retrying with backup model: {}", g_OllamaModelBackup);
            }
        }

        if (useBackupModel)
        {
            requestData["model"] = g_OllamaModelBackup;
        }

        requestDataStr = requestData.dump();

        // Make HTTP POST request using our custom client
        responseBuffer = httpClient.Post(url, requestDataStr);

        //If no response, then fail
        if (responseBuffer.empty())
        {
            //Add a failure counter here to prevent infinite retries between bots
            if (++g_ConsecutiveFailures >= g_MaxFailures)
            {
                if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading", "[Ollama Chat] Maximum consecutive failures reached ({}). Disabling bot temporarily.", g_MaxFailures);
                }
                // Turn on failure pause
                g_FailurePause.store(true);
                // Start failure timer
                g_FailureTimer = std::chrono::steady_clock::now();
                // return empty so that it is not put into the chat triggering more replies
                return "";
            }

            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] Failed to reach Ollama AI.");
            }
            success = false;
            errMsg = "Failed to reach Ollama AI.";
        }
        
        if(success)
        {
            ss = std::stringstream(responseBuffer);
            
            try
            {
                while (std::getline(ss, line))
                {
                    if (line.empty() || std::all_of(line.begin(), line.end(), isspace))
                        continue;

                    nlohmann::json jsonResponse = nlohmann::json::parse(line);

                    if (jsonResponse.contains("response") && !jsonResponse["response"].get<std::string>().empty())
                    {
                        extractedResponse << jsonResponse["response"].get<std::string>();
                    } 
                    else if(jsonResponse.contains("error"))
                    {
                        if(g_DebugEnabled)
                        {
                            LOG_INFO("server.loading", "[Ollama Chat] API Error: {}", jsonResponse["error"].get<std::string>());
                        }
                        success = false;
                        errMsg = "Ollama AI returned error.";
                    }
                }
            }
            catch (const std::exception& e)
            {
                if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading",
                            "[Ollama Chat] JSON Parsing Error: {}",
                            e.what());
                }
                success = false;
                errMsg = "Error processing response.";
            }
        }

        //If we haven't failed yet
        if(success)
        {
            botReply = extractedResponse.str();

            botReply = ExtractTextBetweenDoubleQuotes(botReply);

            if (botReply.empty())
            {
                if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading", "[Ollama Chat] No valid response extracted.");
                }
                errMsg = "I'm having trouble understanding.";
                success = false;
            }

            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] Parsed bot response: {}", botReply);

                if (g_ThinkModeEnableForModule)
                {
                    if(g_DebugEnabled)
                    {
                        LOG_INFO("server.loading", "[Ollama Chat] Bot used think.");
                    }
                }
            }
        }
        //Another catch of the failure counter 
        if(!success)
        {
            if (++g_ConsecutiveFailures >= g_MaxFailures)
            {
                if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading", "[Ollama Chat] Maximum consecutive failures reached ({}). Disabling bot temporarily.", g_MaxFailures);
                }
                // Turn on failure pause
                g_FailurePause.store(true);
                // Start failure timer
                g_FailureTimer = std::chrono::steady_clock::now();
                return "";
            }

            //If we hit the max retries return failure
            if(retryCount >= maxRetries)
            {
                return errMsg;
            }
            retryCount++;
        }
    }

    //Reset failure counter on success
    g_ConsecutiveFailures.store(0);

    //Add delay here if enabled
    if (g_EnableResponseDelay)
    {
        uint32_t currentTimeMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count();
        //Actual delay time
        uint32_t elapsedTimeMs = currentTimeMs - startTimeMs;
        //Calculate delay time
        uint32_t baseDelay = g_MinResponseTimeMs;
        //2/3 words per second, words are 5 characters average
        uint32_t lengthBasedDelay =  (static_cast<float>(botReply.length()) / 5.0f*2.0f/3.0f)*1000.0f;
        uint32_t randomDelay = rand() % (g_MaxResponseTimeMs - g_MinResponseTimeMs + 1);
        //lerp between length based and random
        baseDelay += static_cast<uint32_t>(lengthBasedDelay * g_ResponseWeightedByMessageLength);
        baseDelay += static_cast<uint32_t>(randomDelay * (1.0f - g_ResponseWeightedByMessageLength));

        //Clamp to max
        if (baseDelay > g_MaxResponseTimeMs)
            baseDelay = g_MaxResponseTimeMs;

        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Applying response delay of {} ms.", baseDelay);
        }

        //If we've already exceeded the delay, skip sleeping
        if (elapsedTimeMs < baseDelay)
            std::this_thread::sleep_for(std::chrono::milliseconds(baseDelay-elapsedTimeMs));
    }

    return botReply;
}

QueryManager g_queryManager;

// Interface function to submit a query.
std::future<std::string> SubmitQuery(const std::string& prompt)
{
    return g_queryManager.submitQuery(prompt);
}