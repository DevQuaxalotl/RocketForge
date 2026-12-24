// RLBotInputDelayMeter follows LagMeter in catsim-better-inputs (https://github.com/adventure-gpt/catsim-better-inputs),
// which is used under this license:
//
// MIT License
//
// Copyright (c) 2026 adventure-gpt
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "RLBotTiming.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <vector>

using namespace RLGC;

namespace {
    // A change that no packet shows within this many frames is dropped as lost, such as one sent while the car was demolished.
    constexpr uint32_t PENDING_MAX_AGE_FRAMES = 40;
    constexpr size_t MAX_PENDING = 16;
    constexpr size_t MAX_SAMPLES = 64;

    // The game applies an analog input as one byte: k/127 at or above zero and k/128 below.
    float GameAxis(float value) {
        value = std::clamp(value, -1.f, 1.f);

        return value >= 0.f ? std::floor(value * 127.f + 0.5f) / 127.f : -std::floor(-value * 128.f + 0.5f) / 128.f;
    }

    // Equal as the game applies them, so a packet's rounded input still matches the controls that were sent.
    bool SameControls(const Action& a, const Action& b) {
        constexpr int AXIS_AMOUNT = 5;

        for (int i = 0; i < AXIS_AMOUNT; i++) {
            if (GameAxis(a[i]) != GameAxis(b[i]))
                return false;
        }

        return (a.jump > 0.5f) == (b.jump > 0.5f) && (a.boost > 0.5f) == (b.boost > 0.5f) && (a.handbrake > 0.5f) == (b.handbrake > 0.5f);
    }
}

bool RLBotWaitsForKickoff(rlbot::flat::MatchPhase phase, bool wasWaiting) {
    using rlbot::flat::MatchPhase;

    const bool betweenEpisodes = phase == MatchPhase::Countdown || phase == MatchPhase::GoalScored || phase == MatchPhase::Replay;
    const bool playing = phase == MatchPhase::Kickoff || phase == MatchPhase::Active;

    return betweenEpisodes || (wasWaiting && !playing);
}

RLBotPacketStep RLBotPacketClock::Advance(uint32_t frame) {
    // Unsigned, so a frame that went back wraps to a huge gap and restarts as well.
    const uint32_t elapsed = frame - _frame;
    const bool restarted = !_started || elapsed > (uint32_t)MAX_GAP_TICKS;

    _started = true;
    _frame = frame;

    return {restarted ? 0 : (int)elapsed, restarted};
}

void RLBotPacketClock::Restart() {
    _started = false;
}

void RLBotInputDelayMeter::Sent(uint32_t frame, const Action& controls) {
    if (_hasSent && !SameControls(controls, _lastSent)) {
        _pending.push_back({frame, controls, _lastSent});

        if (_pending.size() > MAX_PENDING)
            _pending.pop_front();
    }

    _lastSent = controls;
    _hasSent = true;
}

void RLBotInputDelayMeter::Seen(uint32_t frame, const Action& lastInput, int packetTicks) {
    while (!_pending.empty() && frame - _pending.front().frame > PENDING_MAX_AGE_FRAMES)
        _pending.pop_front();

    // A packet that still shows the input from before an earlier change would pass for a later change back to that input.
    bool matchesOlderInput = false;

    for (size_t i = 0; i < _pending.size(); i++) {
        const Change& change = _pending[i];
        const uint32_t age = frame - change.frame;
        const bool showsChange = SameControls(lastInput, change.sent) && !SameControls(lastInput, change.before);
        const bool ambiguous = matchesOlderInput;

        matchesOlderInput = matchesOlderInput || SameControls(lastInput, change.before);

        if (age == 0 || !showsChange || ambiguous)
            continue;

        // A packet that covers several ticks may show a change that applied on the first of them,
        // so it only bounds the delay from below.
        const int unseenTicks = std::max(0, packetTicks - 1);
        const int delay = std::max(1, (int)age - unseenTicks);
        std::deque<int>& samples = unseenTicks == 0 ? _exactSamples : _shortestSamples;

        samples.push_back(delay);

        if (samples.size() > MAX_SAMPLES)
            samples.pop_front();

        // The game has moved past every change sent before this one.
        _pending.erase(_pending.begin(), _pending.begin() + i + 1);
        break;
    }
}

int RLBotInputDelayMeter::Delay() const {
    // Shortest delays read low when packets skip ticks, so they count only while exact measurements are too few.
    const std::deque<int>& samples = (int)_exactSamples.size() >= MIN_SAMPLES ? _exactSamples : _shortestSamples;

    if ((int)samples.size() < MIN_SAMPLES)
        return 1;

    std::vector<int> sorted(samples.begin(), samples.end());
    std::sort(sorted.begin(), sorted.end());

    return sorted[sorted.size() / 2];
}

void RLBotInputDelayMeter::ClearPending() {
    _pending.clear();
    _hasSent = false;
}

int RLBotSendDelayTicks(int actionDelay, int inputDelay) {
    const int gameDelay = std::max(0, inputDelay - 1);

    return std::max(0, actionDelay - gameDelay);
}

int RLBotLookAheadTicks(int actionDelay, int inputDelay) {
    const int gameDelay = std::max(0, inputDelay - 1);

    return std::max(0, gameDelay - actionDelay);
}

void RLBotSentControls::Sent(uint32_t frame, const Action& controls) {
    _records.push_back({frame, controls});

    if (_records.size() > MAX_RECORDS)
        _records.pop_front();
}

int RLBotSentControls::NewestDue(uint32_t frame, int inputDelay) const {
    int record = (int)_records.size() - 1;

    // Frame differences stay right across wraparound.
    while (record != NO_RECORD && (int32_t)(frame - _records[record].frame) < inputDelay)
        record--;

    return record;
}

std::vector<Action> RLBotSentControls::Upcoming(uint32_t frame, int ticks, int inputDelay, const Action& shown) const {
    // Before the first record the car had the neutral controls an episode starts with.
    const auto isShown = [&](int record) { return SameControls(record == NO_RECORD ? Action{} : _records[record].controls, shown); };
    int applied = NewestDue(frame, inputDelay);

    int previousControls = applied;
    while (previousControls != NO_RECORD && SameControls(_records[previousControls].controls, _records[applied].controls))
        previousControls--;

    // A packet that shows neither the controls due nor the ones before them, which are only late to change, got newer ones early.
    if (!isShown(applied) && !isShown(previousControls)) {
        for (int record = applied + 1; record < (int)_records.size(); record++) {
            if (isShown(record)) {
                applied = record;
                break;
            }
        }
    }

    std::vector<Action> upcoming;

    for (int tick = 1; tick <= ticks; tick++) {
        applied = std::max(applied, NewestDue(frame + tick, inputDelay));
        upcoming.push_back(applied == NO_RECORD ? shown : _records[applied].controls);
    }

    return upcoming;
}

void RLBotSentControls::Clear() {
    _records.clear();
}

std::optional<RLBotTickRange> ParseRLBotTickRange(std::string_view text) {
    const auto readTicks = [](std::string_view digits, int& ticks) {
        const char* end = digits.data() + digits.size();
        const std::from_chars_result parsed = std::from_chars(digits.data(), end, ticks);

        return parsed.ec == std::errc() && parsed.ptr == end && ticks >= 0;
    };

    const size_t dash = text.find('-');
    RLBotTickRange range;

    if (!readTicks(text.substr(0, dash), range.shortest))
        return std::nullopt;

    range.longest = range.shortest;

    if (dash != std::string_view::npos && !readTicks(text.substr(dash + 1), range.longest))
        return std::nullopt;

    if (range.longest < range.shortest)
        return std::nullopt;

    return range;
}

RLGC::Action RLBotOutputDelay::Next(uint32_t frame, const RLGC::Action& decided) {
    if (_held.empty()) {
        const int noDelay = 0;
        _held.push_back({frame, noDelay, RLGC::Action{}});
    }

    const bool changed = !std::ranges::equal(decided, _held.back().action);

    // The same output again adds nothing to the one already on its way.
    if (changed) {
        std::uniform_int_distribution<int> pickDelay(_ticks.shortest, _ticks.longest);
        _held.push_back({frame, pickDelay(_random), decided});
    }

    // Frame differences stay right across wraparound.
    for (size_t i = _held.size() - 1; i > 0; i--) {
        if (frame - _held[i].frame >= (uint32_t)_held[i].delay) {
            _held.erase(_held.begin(), _held.begin() + i);
            break;
        }
    }

    return _held.front().action;
}
