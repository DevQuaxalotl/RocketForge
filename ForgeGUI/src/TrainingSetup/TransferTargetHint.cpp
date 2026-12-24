#include "TransferTargetHint.h"
#include "FormatUtils.h"

#include <RocketForgeLearner/Transfer/TransferLearnConfig.h>

#include <cmath>

namespace {
	constexpr quint64 FADE = RocketForge::TransferLearnConfig::FADE_TIMESTEPS;
	constexpr int DEFAULT_TARGET_NUMERATOR = 5;
	constexpr int DEFAULT_TARGET_DENOMINATOR = 4;
	constexpr int PERCENT = 100;
	constexpr int RATIO_DECIMALS = 2;
}

namespace ForgeGUI {

	quint64 DefaultTransferTarget() {
		return FADE * DEFAULT_TARGET_NUMERATOR / DEFAULT_TARGET_DENOMINATOR;
	}

	QString TransferTargetHint(quint64 target) {
		if (target == 0)
			return QString();

		const QString ratio = TrimTrailingZeros(QString::number(static_cast<double>(target) / FADE, 'f', RATIO_DECIMALS));

		if (target >= FADE) {
			return QString(u"%1\u00D7 fade \u00B7 full student control at %2, then %3 student-only")
				.arg(ratio, FormatShortTimesteps(FADE), FormatShortTimesteps(target - FADE));
		}

		const long long percent = std::llround(static_cast<double>(PERCENT) * static_cast<double>(target) / FADE);

		return QString(u"%1\u00D7 fade \u00B7 student plays ~%2% of episodes by the end").arg(ratio).arg(percent);
	}

} // namespace ForgeGUI
