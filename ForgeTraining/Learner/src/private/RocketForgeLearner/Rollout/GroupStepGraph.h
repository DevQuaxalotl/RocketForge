#pragma once

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#ifdef RG_CUDA_SUPPORT
#include <cuda_runtime_api.h>
#endif

namespace at::cuda {
	struct CUDAGraph;
	struct MemPool;
}

namespace c10::cuda {
	struct CUDAEvent;
	class CUDAStream;
}

namespace RocketForge {
	class NetworkSet;
	class ExclusiveCudaStream;
	class RecentPolicyEnsemble;

	/**
	 * A group's recent opponents: the opponent-arena rows, a packed [activeSlot, rowsPerSlot] table of group-local player indices,
	 * and for each opponent-arena row its flat index in that table (-1 for a learner row).
	 */
	struct GroupOpponentInputs {
		RocketForge::RecentPolicyEnsemble& ensemble;

		/** Group-local rows of every player in arenas that can face an opponent; fixed for the collector's lifetime. */
		const torch::Tensor& rows;

		/** Pinned host and device [activeSlot, rowsPerSlot] group-local row indices, packed in ascending slot bit order. */
		torch::Tensor hostPackedRows;
		torch::Tensor packedRows;

		/** Pinned host and device flat indices into packedRows for each entry of rows (-1 for a learner row). */
		const torch::Tensor& hostPackedPos;
		const torch::Tensor& packedPos;

		/**
		 * One bit per ensemble slot that controls any row this step.
		 * Per-slot inference runs only these slots; batched inference runs every slot up to the highest.
		 */
		uint32_t slots = 0;

		/** Per-slot row capacity baked into the packed tensors and captured graph. */
		int64_t rowsPerSlot = 0;
	};

	/**
	 * Samples one action per opponent-arena row, evaluating each active recent slot only on its own packed rows.
	 * Controlled rows receive logits from their assigned slot while preserving the per-row sampling order and RNG draws.
	 * Nothing synchronizes, so a group step graph can capture it, and lockstep collection draws the same random numbers.
	 */
	torch::Tensor SampleRecentOpponentActions(
		const GroupOpponentInputs& opponents,
		const torch::Tensor& states,
		const torch::Tensor& masks,
		bool deterministic,
		float temperature,
		const torch::Tensor& sampleRng = {}
	);

	/** Replaces the controlled opponent rows' actions with chosen, from SampleRecentOpponentActions, and zeroes their log probabilities. */
	void MergeRecentOpponents(
		const GroupOpponentInputs& opponents,
		const torch::Tensor& chosen,
		torch::Tensor& actions,
		torch::Tensor& logProbs
	);

	/** SampleRecentOpponentActions, then MergeRecentOpponents. */
	void SampleRecentOpponents(
		const GroupOpponentInputs& opponents,
		const torch::Tensor& states,
		const torch::Tensor& masks,
		bool deterministic,
		float temperature,
		torch::Tensor& actions,
		torch::Tensor& logProbs,
		const torch::Tensor& sampleRng = {}
	);

	/** One static opponent version a group plays, inferred over every one of the group's opponent rows each step. */
	struct GroupStaticSlot {
		const RocketForge::NetworkSet* models = nullptr;
		bool deterministic = false;

		/** Pinned host rows in the version's own observation and action layout, written before each step, and their device copies. */
		torch::Tensor hostObs, hostMasks, obs, masks;
	};

	/** A group's static opponents: for each of its opponent rows, the slot that decides the row's action this step (-1 for none). */
	struct GroupStaticInputs {
		/** The same group-local rows as the recent opponents'. */
		const torch::Tensor& rows;

		/** Pinned host owners, written before each step, and the device copy the step reads. */
		const torch::Tensor& hostOwners;
		const torch::Tensor& owners;

		std::vector<GroupStaticSlot> slots;
	};

	/** How many slots sample at random; each takes one reserved sampler launch, after the learner's and the recent opponents'. */
	int StochasticSlots(const GroupStaticInputs& statics);

	/**
	 * Samples one action per opponent row from the slot's own observations and masks.
	 * Nothing synchronizes, so a group step graph can capture it, and lockstep collection draws the same random numbers.
	 * sampleRng is the slot's reserved seed/offset pair, or undefined to draw from the device; a deterministic slot draws nothing.
	 */
	torch::Tensor SampleStaticSlot(const GroupStaticSlot& slot, float temperature, const torch::Tensor& sampleRng = {});

	/** Replaces each row's action with its owning slot's, from slotActions in slot order, and zeroes those rows' log probabilities. */
	void MergeStaticOpponents(
		const GroupStaticInputs& statics,
		const std::vector<torch::Tensor>& slotActions,
		torch::Tensor& actions,
		torch::Tensor& logProbs
	);

	/** One arena group's rows of the fixed staging and grid storage. */
	struct GroupStepInputs {
		const RocketForge::NetworkSet& models;
		bool deterministic;
		float temperature, minActionProbability;
		int64_t step;

		/** The group's pinned host staging, and the device copies the policy reads. */
		const torch::Tensor& hostStates;
		const torch::Tensor& hostMasks;
		const torch::Tensor& states;
		const torch::Tensor& masks;

		/** The rollout grid's player-by-step storage. */
		const torch::Tensor& gridStates;
		const torch::Tensor& gridMasks;
		const torch::Tensor& gridLogProbs;
		const torch::Tensor& gridEntropies;

		/** The group's pinned host actions. */
		const torch::Tensor& hostActions;

		/** Null when no row of the group plays a recent version. */
		const GroupOpponentInputs* opponents = nullptr;

		/** Null when no row of the group plays a static version. */
		const GroupStaticInputs* statics = nullptr;
	};

	/**
	 * One CUDA replay uploads an arena group's rows, samples their actions,
	 * writes the rollout grid and returns the actions to the host.
	 * A device-side step counter picks the grid step, so one graph replays for every step.
	 * Where the gate kernel loads, each replay first waits on the device for a ticket the host writes,
	 * so a step can be launched before its rows are staged and released once they are.
	 */
	class GroupStepGraph {
	public:
		/** The most sampler launches one step can reserve: the learner's, the recent opponents', and one per static version. */
		static constexpr int MAX_SAMPLERS = 2 + std::numeric_limits<uint32_t>::digits;

		/** Starts without a graph. */
		GroupStepGraph();

		/** Defined where CUDAGraph is complete. */
		~GroupStepGraph();

		/** Restarts the device step counter at the grid's first step; call it before the rollout's first Prepare. */
		void BeginRollout();

		/**
		 * Captures the graph if its inputs, networks or settings changed.
		 * Returns false when the step needs ordinary collection, having queued nothing.
		 * A step that can't be captured makes the graph unusable for good.
		 * A capture that failed is tried again at a later rollout, waiting twice as many rollouts after each failure in a row.
		 * Throws when the device itself failed.
		 * A prelaunched step is kept for Replay to commit when the step and everything the graph bakes in still match;
		 * otherwise it's cancelled first.
		 */
		bool Prepare(const GroupStepInputs& inputs);

		/**
		 * Queues the prepared step, or commits the prelaunched one, and advances the grid counter.
		 * Work queued on the current stream afterwards runs after the step.
		 */
		void Replay();

		/**
		 * Launches the graph for the counter's step before its rows are staged; it waits on the device until Replay or CancelPrelaunch.
		 * Work already queued on the current stream runs first; work queued on it later doesn't wait for the step until Replay.
		 * The caller must release the gate before waiting for the whole device. Random draws are reserved only on commit.
		 * Returns false, launching nothing, without a captured graph or the gate kernel, or with a step already prelaunched.
		 */
		bool Prelaunch();

		/**
		 * Lets a prelaunched step run on whatever rows are staged, waits for it,
		 * and undoes its counter step. A cancelled step consumes no random draws.
		 * The step still overwrites its grid row and host actions, which the rerun writes again.
		 * Returns whether there was a step to cancel.
		 */
		bool CancelPrelaunch();

		/**
		 * Reruns the last replay as an ordinary one when its gate stopped waiting for its ticket,
		 * since that step then ran on rows that may not have been staged yet.
		 * The rerun reads the rows staged now and takes the step's own random draws, so it gives what a step that waited would.
		 * Call it after the replay finished and before reading its outputs.
		 * Work queued on the current stream afterwards runs after the rerun.
		 * Returns whether the step reran.
		 */
		bool RerunTimedOutStep();

	private:
		/** Everything a captured graph bakes in; a change means capturing again. */
		struct Key {
			const void* policy = nullptr;
			const void* sharedHead = nullptr;
			uint64_t generation = 0;
			bool fp16 = false, deterministic = false;
			float temperature = 0, minActionProbability = 0;
			int64_t gridSteps = 0;
			std::array<const void*, 9> storage = {};

			/** The ensemble and the opponent rows' buffers; null without opponents. */
			const RecentPolicyEnsemble* ensemble = nullptr;
			std::array<const void*, 5> opponentStorage = {};
			uint32_t opponentSlots = 0;
			int64_t opponentRowsPerSlot = 0;
			uint64_t opponentInputGeneration = 0;

			/** Each static slot's networks, sampling and buffers, then the static owners' buffers. */
			std::vector<const void*> statics;

			/** Sampler launches each replay reserves random draws for: none when every sampler is deterministic. */
			int samplers = 0;

			bool operator==(const Key&) const = default;
		};

		static Key MakeKey(const GroupStepInputs& inputs);

		/** Whether the build and the action spaces allow a captured step at all. */
		static bool CanCapture(const GroupStepInputs& inputs, const Key& key);

		/** Captures the step into _graph; false when that failed, with the reason logged for the first failure in a row. */
		bool Capture(const GroupStepInputs& inputs);
		void RecordStep(const GroupStepInputs& inputs, bool hasCopyKernel, bool stagedRng);

		/** Creates the replay stream and the ticket words, and returns whether the gate kernel can run with them. */
		bool PrepareGate(const torch::Device& device);

		/** Whether a gate stopped waiting since the last call; clears the flag. */
		bool TakeGateTimeout();

		/** Queues a replay on the replay stream after the current stream's queued work. */
		void Launch();
		void WriteTicket();

#ifdef RG_CUDA_SUPPORT

		/**
		 * The current graph's memory pool, replaced at each capture, which releases the previous graph's memory.
		 * A pool's memory is never lent to other allocations, and freed blocks are only reused on the stream that used them.
		 * Every capture uses the same stream, which no other component shares,
		 * because releasing any graph releases the cuBLAS workspace of the stream it was captured on.
		 * Declared before the graph so the graph is destroyed first.
		 */
		std::unique_ptr<at::cuda::MemPool> _pool;
		std::unique_ptr<ExclusiveCudaStream> _captureStream;
		c10::DeviceIndex _poolDevice = -1;

		/**
		 * Side streams for the opponent forwards, which run alongside the learner's inside the graph: recent first, then static.
		 * Exclusive like the capture stream, and declared before the graph so the graph is destroyed first.
		 */
		std::vector<std::unique_ptr<ExclusiveCudaStream>> _opponentStreams;

		std::unique_ptr<at::cuda::CUDAGraph> _graph;

		/** Replays run on a stream of their own, so work queued on the caller's stream never waits behind a gate. */
		cudaStream_t _replayStream = nullptr;
		std::unique_ptr<c10::cuda::CUDAEvent> _callerReady, _replayed;
#endif

		/** Pinned host words the gate reads and writes, and the device word holding the next ticket it waits for. */
		torch::Tensor _hostTicket, _hostTimedOut, _expectedTicket;

		uint32_t _nextTicket = 0;
		bool _gated = false, _prelaunched = false;

		/**
		 * Staging for the committed sampler launches, each with its own seed and offset:
		 * the learner's, the recent opponents', then each stochastic static slot's.
		 */
		torch::Tensor _hostRng, _deviceRng;

		Key _key;
		torch::Tensor _step;

		/** The step the device counter holds; a mismatch skips the graph until the next rollout. */
		int64_t _counterStep = 0;

		bool _unusable = false;

		/** Failed captures since the last one that worked, and the BeginRollout calls left until the next try. */
		int _failedCaptures = 0, _rolloutsUntilRetry = 0;
	};
}
