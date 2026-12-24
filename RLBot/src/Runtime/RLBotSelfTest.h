#pragma once

struct SharedBotContext;

/** Ten seconds of play for each team size, enough for over a hundred decisions. */
constexpr int RLBOT_SELF_TEST_TICKS = 1200;

/** What RunRLBotSelfTest looks at. */
enum class RLBotSelfTestMode {
    /** Whether the bot plays at all, on either team: runs as fast as it can and fails on an error or an unusable output. */
    CHECK,

    /** How long the bot takes to answer a packet: runs at the game's speed, waiting between packets as a bot does in a match. */
    BENCH,
};

/**
 * Plays the bot in simulated matches without RLBot or Rocket League, for matchTicks at each team size it was built for,
 * and prints the results.
 * With model routing it plays the matches of every route and the default model's team sizes instead, each with the model a match would get.
 * The bot runs through RLBotBot, as in a match, with context's device, team batching, shadow arena and delays.
 * Throws when the bot can't be set up, gives an unusable output, or has a route for bigger teams than its model was built for.
 * Ends the process with EXIT_FAILURE and the reason when the bot's own code throws during play.
 */
void RunRLBotSelfTest(const SharedBotContext& context, RLBotSelfTestMode mode, int matchTicks = RLBOT_SELF_TEST_TICKS);
