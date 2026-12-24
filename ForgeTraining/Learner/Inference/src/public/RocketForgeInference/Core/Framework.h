#pragma once

#include <RLGymCPP/BasicTypes/Lists.h>
using RLGC::FList;
using RLGC::IList;

#define RG_SLEEP(ms) std::this_thread::sleep_for(std::chrono::milliseconds(ms))
