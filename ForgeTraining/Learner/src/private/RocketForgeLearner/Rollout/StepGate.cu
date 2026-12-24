#include "StepGate.cuh"

namespace {
	// Sleep between mapped reads so polling leaves bandwidth for the step's own copies.
	constexpr unsigned int POLL_NANOSECONDS = 500;

	__device__ uint64_t GlobalNanoseconds() {
		uint64_t time;
		asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
		return time;
	}

	// Acquiring the ticket makes the staged host writes visible to this kernel and later work on the stream.
	__device__ uint32_t LoadAcquire(const uint32_t* word) {
		uint32_t value;
		asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(word) : "memory");
		return value;
	}

	__global__ void WaitForTicket(
		const uint32_t* ticket,
		uint32_t* expected,
		uint32_t* timedOut,
		const int64_t* hostRng,
		int64_t* deviceRng,
		int rngWords,
		uint64_t timeoutNanoseconds
	) {
		const uint32_t wanted = *expected;
		const uint64_t start = GlobalNanoseconds();

		while (static_cast<int32_t>(LoadAcquire(ticket) - wanted) < 0) {
			if (GlobalNanoseconds() - start > timeoutNanoseconds) {
				*reinterpret_cast<volatile uint32_t*>(timedOut) = 1;
				__threadfence_system();
				break;
			}

			__nanosleep(POLL_NANOSECONDS);
		}

		for (int i = 0; i < rngWords; ++i)
			deviceRng[i] = hostRng[i];

		*expected = wanted + 1;
	}
}

cudaError_t RocketForge::StepGateStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, WaitForTicket);
}

void RocketForge::LaunchStepGate(
	const uint32_t* ticket,
	uint32_t* expected,
	uint32_t* timedOut,
	const int64_t* hostRng,
	int64_t* deviceRng,
	int rngWords,
	uint64_t timeoutNanoseconds,
	cudaStream_t stream
) {
	const unsigned int oneBlock = 1, oneThread = 1;
	WaitForTicket<<<oneBlock, oneThread, 0, stream>>>(ticket, expected, timedOut, hostRng, deviceRng, rngWords, timeoutNanoseconds);
}
