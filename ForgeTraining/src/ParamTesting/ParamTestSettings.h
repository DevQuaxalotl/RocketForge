#pragma once

#include "TrainingSetup/TrainingParameterOverride.h"
#include <RocketForgeInference/Core/JsonArchive.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

/**
 * The paramTest block of a settings file.
 * A param test trains one shared chain of stages once per arm:
 * the chain is the list of stages, each continuing the segment the one before it trained,
 * and an arm is one run of the whole chain on its own branch with its own overrides.
 * ExpandParamTest (ParamTestExpansion.h) turns it into an ordinary stage queue.
 */
namespace RocketForgeTraining {

	/** How every arm of a param test begins. */
	struct ParamTestStart {
		enum class Mode {
			New,
			Segment,
		};

		Mode mode = Mode::New;

		/** Used only when mode is Segment: the stage and segment every arm starts from. */
		std::string sourceStage;
		std::string sourceSegmentId;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** One stage of the chain every arm trains through. */
	struct ParamTestChainStage {
		std::string stageName;
		uint64_t    targetTotalTimesteps = 0;
		std::optional<bool> warmStartPolicy;
		std::optional<int> warmStartIterations;
		bool        staticOpponentsEnabled = false;
		std::string notes;
		std::vector<StageParameterOverride> parameterOverrides;

		/** Loading records an error for each StageSettings key that the chain expansion sets itself. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** One arm: the whole chain on its own branch with its own overrides. */
	struct ParamTestArm {
		std::string name;
		std::string notes;
		std::vector<StageParameterOverride> parameterOverrides;

		/** Runner bookkeeping: one slot per chain stage. */
		std::vector<std::string> segmentIds;

		/** Runner bookkeeping: set when the arm was abandoned; a skipped arm expands to no entries. */
		bool skipped = false;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** A shared stage chain trained once per arm. */
	struct ParamTestSettings {
		ParamTestStart start;
		std::vector<ParamTestChainStage> chain;
		std::vector<ParamTestArm> arms;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** Where an expanded queue entry came from. */
	struct ParamTestOrigin {
		size_t armIndex = 0;
		size_t chainIndex = 0;
	};
}
