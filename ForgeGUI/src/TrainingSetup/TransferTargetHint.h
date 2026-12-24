#pragma once

#include <QString>

namespace ForgeGUI {

	/** The target a new transfer row starts with: a quarter past the fade, so the student plays alone for the last stretch. */
	quint64 DefaultTransferTarget();

	/** What a transfer target means for the student's share of episodes; empty for 0, which the spin box shows as "No limit". */
	QString TransferTargetHint(quint64 target);

} // namespace ForgeGUI
