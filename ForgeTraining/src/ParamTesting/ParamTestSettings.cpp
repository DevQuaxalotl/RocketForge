#include "ParamTestSettings.h"

namespace RocketForgeTraining {

	static const RocketForge::EnumNames<ParamTestStart::Mode> PARAM_TEST_START_MODE_NAMES = {{
		{ParamTestStart::Mode::New, "new"},
		{ParamTestStart::Mode::Segment, "segment"},
	}};

	void ParamTestStart::Serialize(RocketForge::JsonArchive& ar) {
		ar.EnumField("mode", mode, PARAM_TEST_START_MODE_NAMES);
		ar.Field("sourceStage", sourceStage);
		ar.Field("sourceSegmentId", sourceSegmentId);
	}

	void ParamTestChainStage::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("stageName", stageName);
		ar.Field("targetTotalTimesteps", targetTotalTimesteps);
		ar.Field("warmStartPolicy", warmStartPolicy);
		ar.Field("warmStartIterations", warmStartIterations);
		ar.Field("staticOpponentsEnabled", staticOpponentsEnabled);
		ar.Field("notes", notes);
		ar.Field("parameterOverrides", parameterOverrides);

		if (ar.IsLoading()) {
			const char* expansionOwnedKeys[] = {
				"branchName", "bootstrap", "versionIncrement", "versionOverride", "createdSegmentId", "requestedSetup", "startsNewChain",
			};

			for (const char* key : expansionOwnedKeys)
				if (ar.Contains(key))
					ar.FieldError(key, "is set by the chain expansion and cannot appear in a param test chain stage");
		}
	}

	void ParamTestArm::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("name", name);
		ar.Field("notes", notes);
		ar.Field("parameterOverrides", parameterOverrides);

		if (ar.IsLoading() || !segmentIds.empty())
			ar.Field("segmentIds", segmentIds);

		if (ar.IsLoading() || skipped)
			ar.Field("skipped", skipped);
	}

	void ParamTestSettings::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("start", start);
		ar.Field("chain", chain);
		ar.Field("arms", arms);
	}
}
