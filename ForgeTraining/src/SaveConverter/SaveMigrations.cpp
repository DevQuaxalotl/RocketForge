#include "SaveMigrationSteps.h"

const std::vector<RocketForge::SaveMigration>& RocketForge::SaveMigrations() {
	// A first-release save takes every step in order; one from a development build takes those since its {release, dev revision}.
	// A later format adds its steps after these, before the setup hashes.
	static const std::vector<SaveMigration> migrations = {
		{FIRST_RELEASE_SAVE_FORMAT, "checkpoint statistics", MigrateCheckpointStats},
		{{2, 5}, "policy version compatibility records", MigratePolicyVersionStats},
		{FIRST_RELEASE_SAVE_FORMAT, "skill benchmark layout", MigrateBenchmarks},
		{FIRST_RELEASE_SAVE_FORMAT, "imported model manifests", MigrateImportedModels},
		{FIRST_RELEASE_SAVE_FORMAT, "segments and their ids", MigrateSegments},
		{FIRST_RELEASE_SAVE_FORMAT, "skill ratings", MigrateSkillRatings},
		{FIRST_RELEASE_SAVE_FORMAT, "agent and training setups", MigrateSetups},
		{FIRST_RELEASE_SAVE_FORMAT, "WienerAdam optimizer archives", MigrateOptimizerArchives},
		{{2, 2}, "critic value heads and layer norm in agent setups", MigrateCriticSetups},
		{{2, 3}, "entropy and Fisher calibrations", MigrateControllerCheckpoints},
		{{2, 4}, "behaviour versions in agent setups", MigrateBehaviorVersions},
		{{2, 5}, "renamed rewards", MigrateRewardNames},
		// Folders already at 2-dev.6 can hold such networks too; loading a checkpoint of one warns.
		{{2, 5}, "observation scaling in dense networks", MigrateObservationScaling},
		// Last, and from the newest format, so the recorded hashes follow every change above.
		{{2, 5}, "segment setup hashes", MigrateSegmentSetupHashes},
	};
	return migrations;
}
