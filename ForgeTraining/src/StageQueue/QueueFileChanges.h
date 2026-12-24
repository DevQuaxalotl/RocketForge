#pragma once

#include "Settings/ForgeSettings.h"

namespace RocketForgeTraining {
	/** A queue as an editor last had it in step with its settings file. */
	struct QueueEditBase {
		/** The settings file as last loaded or saved. */
		ForgeSettings file;

		/** What the editor showed for that file before the user edited it, which can word the same choice differently. */
		ForgeSettings shown;
	};

	/** True when both would be saved as the same file. */
	bool IsSameSettingsFile(const ForgeSettings& a, const ForgeSettings& b);

	/**
	 * Takes the progress that a run recorded in onDisk since base was loaded into edited, and keeps the user's own edits.
	 * edited's entries must stand in the same order as base's.
	 * Returns false, leaving edited as it was, when the two can't be combined:
	 * the file changed in more than recorded progress, edited has another build or number of entries,
	 * the run recorded progress for an entry that now trains another stage,
	 * or the user edited an entry's target or start and the run rewrote it too.
	 */
	bool AdoptRecordedQueueProgress(ForgeSettings& edited, const QueueEditBase& base, const ForgeSettings& onDisk);
}
