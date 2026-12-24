#pragma once

#include <vector>

namespace RocketForge {
    struct InferUnit;
}

/** Receives optional policy telemetry without coupling the runtime to development tooling. */
class RLBotPolicyObserver {
public:
    virtual ~RLBotPolicyObserver() = default;

    /** Whether the runtime should collect action probabilities and other diagnostics for the callbacks. */
    virtual bool CapturePolicyDiagnostics() const = 0;

    /** Called once the policy has loaded, with how long loading took. */
    virtual void OnPolicyRuntimeReady(double startupMicros) = 0;

    /** Called after each single-car inference with the chosen action and how long it took. */
    virtual void OnPolicyInference(int actionId, double inferenceMicros, const RocketForge::InferUnit& inferUnit) = 0;

    /** Row-major diagnostics; elapsed time covers the whole batch, not each car. */
    virtual void OnPolicyBatchInference(
        const std::vector<unsigned>& indices,
        const std::vector<int>& actions,
        double inferenceMicros,
        const RocketForge::InferUnit& inferUnit
    ) {
        // Single-car batches forward to OnPolicyInference, so per-car observers need not override this.
        if (actions.size() == 1)
            OnPolicyInference(actions.front(), inferenceMicros, inferUnit);
    }
};
