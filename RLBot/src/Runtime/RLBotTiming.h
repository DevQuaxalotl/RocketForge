#pragma once

#include <RLGymCPP/BasicTypes/Action.h>
#include <rlbot/Bot.h>

#include <cstdint>
#include <deque>
#include <optional>
#include <random>
#include <string_view>

/**
 * Whether the bot sits out a packet of this phase, because no episode is in play.
 * A goal, its replay and the countdown start a wait, which then lasts until a kickoff or active play:
 * a pause or any other phase in between doesn't end it.
 */
bool RLBotWaitsForKickoff(rlbot::flat::MatchPhase phase, bool wasWaiting);

/** How far the game moved between two packets. */
struct RLBotPacketStep {
    /** Physics ticks since the previous packet; 0 for a restart and for a repeated packet. */
    int ticks = 0;

    /** True for the first packet, and for one that doesn't continue the previous: its frame went back or jumped too far ahead. */
    bool restarted = false;
};

/** Counts the physics ticks between packets from their frame numbers, which stay exact where game seconds round. */
class RLBotPacketClock {
public:
    /** The longest gap between packets, in ticks, that still counts as continuous play. */
    static constexpr int MAX_GAP_TICKS = 60;

    /** Moves the clock to the packet of this frame, and returns how far that is from the previous packet. */
    RLBotPacketStep Advance(uint32_t frame);

    /** Makes the next packet a restart. */
    void Restart();

private:
    bool _started = false;
    uint32_t _frame = 0;
};

/**
 * Measures the game's input delay for one car:
 * controls sent in answer to the packet of frame F first apply on frame F + Delay().
 * A delay of 1 means the very next tick uses them, which is the least the game allows.
 * It watches for a change in the controls sent, then for the first packet whose input for the car shows that change.
 */
class RLBotInputDelayMeter {
public:
    /** How many measurements Delay() needs before it reports their median. */
    static constexpr int MIN_SAMPLES = 4;

    /** Records the controls sent for the car in answer to the packet of this frame. */
    void Sent(uint32_t frame, const RLGC::Action& controls);

    /**
     * Records the input that the packet of this frame reports for the car.
     * packetTicks is the number of physics ticks the packet covers.
     * A packet that covers one tick gives an exact measurement;
     * one that covers more gives only the shortest delay it allows.
     */
    void Seen(uint32_t frame, const RLGC::Action& lastInput, int packetTicks);

    /**
     * The median of the recent exact measurements once there are MIN_SAMPLES of them;
     * else the median of the shortest delays, which never exceeds the truth; else 1.
     */
    int Delay() const;

    /** Forgets the changes not yet seen in a packet, as when play stops; the measurements stay. */
    void ClearPending();

private:
    struct Change {
        uint32_t frame;
        RLGC::Action sent;
        RLGC::Action before;
    };

    std::deque<Change> _pending;
    std::deque<int> _exactSamples;
    std::deque<int> _shortestSamples;
    RLGC::Action _lastSent = {};
    bool _hasSent = false;
};

/**
 * Ticks to hold a decided action before sending it, so that it first applies when it did in training.
 * Training applies an action actionDelay ticks after the state it was decided on,
 * and the game adds inputDelay - 1 ticks of its own.
 * Returns 0 when the game's share is the larger: the action goes out at once, and still lands late.
 */
int RLBotSendDelayTicks(int actionDelay, int inputDelay);

/**
 * Ticks past the packet that the policy should decide on, so an action the game applies late still lands where training applied it:
 * the game's share of the delay, inputDelay - 1, beyond what actionDelay covers by sending early.
 */
int RLBotLookAheadTicks(int actionDelay, int inputDelay);

/** The controls the runner sent for one car on recent packets, to tell which the game applies on a tick to come. */
class RLBotSentControls {
public:
    /** More packets than a game's input delay spans; past it, Upcoming falls back to the input the packet shows. */
    static constexpr size_t MAX_RECORDS = 64;

    /** Records the controls sent in answer to the packet of this frame. */
    void Sent(uint32_t frame, const RLGC::Action& controls);

    /**
     * The controls the game applies on each of the ticks after the packet of this frame, the first tick first.
     * A tick applies the newest controls sent at least inputDelay frames before it, which the game holds until newer ones arrive.
     * shown is the input the packet reports, and stands in when nothing was sent that early.
     * Under uneven lag it can already be newer than the delay says, and the game never goes back to older controls.
     */
    std::vector<RLGC::Action> Upcoming(uint32_t frame, int ticks, int inputDelay, const RLGC::Action& shown) const;

    /** Forgets every record, as when play stops. */
    void Clear();

private:
    struct Record {
        uint32_t frame;
        RLGC::Action controls;
    };

    /** The newest record at least inputDelay frames older than frame, or NO_RECORD. */
    int NewestDue(uint32_t frame, int inputDelay) const;

    static constexpr int NO_RECORD = -1;

    std::deque<Record> _records;
};

/** A number of ticks that may vary between two bounds, both included. */
struct RLBotTickRange {
    int shortest = 0;
    int longest = 0;

    bool Varies() const { return shortest != longest; }
};

/** Reads "3" or "2-5"; empty when text is neither, or when the range runs backwards. */
std::optional<RLBotTickRange> ParseRLBotTickRange(std::string_view text);

/**
 * Holds outputs back some ticks before they go to the game, to test play under more input delay than a machine has.
 * Each change of the controls draws its own delay from the range, as a connection with uneven lag would give it.
 * A change that would arrive after a newer one never reaches the game.
 */
class RLBotOutputDelay {
public:
    /** The same seed draws the same delays. */
    RLBotOutputDelay(RLBotTickRange ticks, uint32_t seed) : _ticks(ticks), _random(seed) {}

    /**
     * The output to send on frame, given the one decided on it:
     * the newest change whose delay has passed, or the output last sent when none has.
     * An episode starts from neutral controls, which is what the game has until its first output arrives.
     */
    RLGC::Action Next(uint32_t frame, const RLGC::Action& decided);

    /** Forgets every output, as when play stops; the draws carry on, so the next episode gets delays of its own. */
    void Clear() { _held.clear(); }

private:
    struct Held {
        uint32_t frame;
        int delay;
        RLGC::Action action;
    };

    RLBotTickRange _ticks;
    std::mt19937 _random;

    /** The output last sent, then those still on their way. */
    std::deque<Held> _held;
};
