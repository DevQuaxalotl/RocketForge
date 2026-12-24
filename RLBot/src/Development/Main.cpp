#include "RLBotDevelopmentExtension.h"
#include "RLBotTrackingScore.h"
#include "Runtime/RunRLBot.h"

#include <cstdio>
#include <string>

int main(int argc, char* argv[])
{
    // Scoring reads a recording offline, so it needs no agent and no RLBot server.
    if (argc > 1 && std::string(argv[1]) == "--score-tracking")
        return RunRLBotTrackingScore(argc, argv);

    const int exitCode = RunRLBot(argc, argv, RLBotLaunchMode::ROCKET_FORGE_DEVELOPMENT, CreateRLBotDevelopmentExtension);

    // The shared help lists the options every runner has; this one is only in the development runner.
    if (argc > 1 && std::string(argv[1]) == "--help")
        std::printf("RLBot --score-tracking RECORDING  Score how closely a simulator follows a recorded match\n");

    return exitCode;
}
