#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace RocketForge {
	/** Queries whether the driver can load the gate kernel on the active device. */
	cudaError_t StepGateStatus();

	/**
	 * Queues a kernel that holds stream until the host has written a ticket at least `*expected` to `ticket`, then advances `*expected`.
	 * `ticket` and `timedOut` are device pointers to mapped pinned host words; `expected` is device memory.
	 * After acquiring its ticket the gate copies the committed samplers' seed and offset words from mapped host memory.
	 * Tickets compare by their wrapped difference, so a host that writes the next ticket before this one is read still passes.
	 * After `timeoutNanoseconds` without its ticket, the kernel sets `timedOut` and lets the stream continue,
	 * so a host that never writes the ticket can't hang the device.
	 */
	void LaunchStepGate(
		const uint32_t* ticket,
		uint32_t* expected,
		uint32_t* timedOut,
		const int64_t* hostRng,
		int64_t* deviceRng,
		int rngWords,
		uint64_t timeoutNanoseconds,
		cudaStream_t stream
	);
}
