#pragma once

#include <RocketForgeInference/Core/Framework.h>

namespace RocketForge {
	namespace KeyPressDetector {
		/** Blocks until a key is pressed and returns it; without a terminal on Linux, blocks until a signal and returns '\0'. */
		char GetPressedChar();
	}
}
