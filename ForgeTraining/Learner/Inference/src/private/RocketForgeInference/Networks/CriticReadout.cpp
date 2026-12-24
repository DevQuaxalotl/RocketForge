#include <RocketForgeInference/Networks/CriticReadout.h>
#include <RocketForgeInference/Inference/ModelManager.h>

using namespace RocketForge;

CriticReadout::CriticReadout(int bins, float support, torch::Device device) :
		_centers(RocketForge::ModelManager::HistogramCenters(RocketForge::ModelManager::HistogramEdges(bins, support, device))) {
}

CriticReadout CriticReadout::ForState(const std::optional<RocketForge::HlGaussCheckpoint>& state, torch::Device device) {
	if (state && state->live)
		return CriticReadout(state->bins, state->support, device);
	return {};
}
