#include "WienerAdam.h"

#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>

using namespace RocketForge;
using torch::Tensor;

namespace {
	// Copies between the host and a device that return before the transfer finishes.
	constexpr bool NON_BLOCKING = true;

	double EffectiveCount(double beta, int64_t count) {
		const double tail = std::pow(beta, count);
		return (1 + beta) / (1 - beta) * (1 - tail) / (1 + tail);
	}

	Tensor Gain(const Tensor& signalToNoise, double momentumCount) {
		// Beyond this ratio the gain rounds to one even in FP64. Saturate before division to avoid inf / inf.
		const Tensor ratio = (signalToNoise * momentumCount).clamp_max(1e30);
		return ratio / (1 + ratio);
	}

	// The filter on one axis is U diag(sqrt(gain)) U^T.
	// Cache it directly on a square axis. A thin factor F represents F F^T without allocating a large square projector.
	Tensor MakeFilterFactor(const Tensor& vectors, const Tensor& scale) {
		if (vectors.size(0) == vectors.size(1))
			return (vectors * scale).mm(vectors.t());
		return vectors * scale.sqrt();
	}

	bool IsWide(const Tensor& matrix) {
		return matrix.size(0) <= matrix.size(1);
	}

	// The Gram matrix on the smaller axis gives the full thin SVD using one symmetric eigendecomposition.
	Tensor SmallGram(const Tensor& matrix) {
		return IsWide(matrix) ? matrix.mm(matrix.t()) : matrix.t().mm(matrix);
	}

	std::vector<Tensor> Flatten(const std::vector<Tensor>& tensors, std::vector<int64_t>& sizes) {
		std::vector<Tensor> flat;

		for (const Tensor& tensor : tensors) {
			flat.push_back(tensor.reshape(-1));
			sizes.push_back(tensor.numel());
		}

		return flat;
	}

	std::vector<Tensor> Unflatten(const Tensor& packed, const std::vector<int64_t>& sizes, const std::vector<Tensor>& shapes) {
		std::vector<Tensor> tensors = packed.split_with_sizes(sizes);
		for (size_t i = 0; i < tensors.size(); ++i)
			tensors[i] = tensors[i].view(shapes[i].sizes());

		return tensors;
	}

	// Copies host tensors of one dtype to the device in a single transfer and returns them in their original shapes.
	std::vector<Tensor> Upload(const std::vector<Tensor>& tensors, const torch::Device& device) {
		if (tensors.empty() || device.is_cpu())
			return tensors;

		std::vector<int64_t> sizes;
		const Tensor packed = torch::cat(Flatten(tensors, sizes)).pin_memory();
		return Unflatten(packed.to(device, NON_BLOCKING), sizes, tensors);
	}

	// Copies tensors of one dtype to the host in a single transfer that the caller waits for only when it needs them.
	class HostCopy {
	public:
		// A side stream keeps the work queued meanwhile from waiting behind the copy, which can wait for the training graph.
		HostCopy(const std::vector<Tensor>& tensors, const std::optional<c10::Stream>& side) : _tensors(tensors) {
			if (tensors.empty() || tensors.front().is_cpu())
				return;

			const Tensor packed = torch::cat(Flatten(tensors, _sizes));
			const torch::Device device = packed.device();
			const c10::Stream current = c10::impl::VirtualGuardImpl(device.type()).getStream(device);
			const c10::Stream stream = side.value_or(current);

			if (stream != current) {
				c10::Event queued(device.type());
				queued.record(current);
				queued.block(stream);
				packed.record_stream(stream);
			}

			// A non-blocking copy to the host lands in pinned memory.
			c10::StreamGuard guard(stream);
			_host = packed.to(torch::kCPU, NON_BLOCKING);
			_done.emplace(device.type());
			_done->record(stream);
		}

		// Returns the tensors on the host in their original shapes.
		std::vector<Tensor> Wait() {
			if (_done) {
				_done->synchronize();
				_tensors = Unflatten(_host, _sizes, _tensors);
				_done.reset();
			}

			return _tensors;
		}

	private:
		std::vector<Tensor> _tensors;
		std::vector<int64_t> _sizes;

		Tensor _host;
		std::optional<c10::Event> _done;
	};
}

WienerAdam::Basis WienerAdam::EstimateBasis(const Directions& half, const Tensor& other, double otherCount, const Noise& noise) const {
	// Estimate the signal in the opposite half so noise that selected a direction cannot also confirm it.
	const Tensor& left = half.left;
	const Tensor& right = half.right;
	const Tensor signal = (left * other.mm(right)).sum(0);
	const Tensor leftPower = (left * noise.left.mm(left)).sum(0);
	const Tensor rightPower = (right * noise.right.mm(right)).sum(0);
	const Tensor noisePower = (leftPower * rightPower / noise.energy.clamp_min(1e-300)).clamp_min(1e-300);
	const Tensor ratio = (signal.square() - noisePower / otherCount).clamp_min(0) / noisePower;
	const Tensor gain = Gain(ratio, _momentumCount) * half.valid;
	if (_config.floor == 1)
		return {{}, {}, gain};

	const Tensor scale = gain.sqrt();
	return {MakeFilterFactor(left, scale), MakeFilterFactor(right, scale), gain};
}

Tensor WienerAdam::Basis::Filter(const Tensor& direction) const {
	if (leftFilter.size(0) != leftFilter.size(1))
		return leftFilter.mm(leftFilter.t().mm(direction).mm(rightFilter));
	if (rightFilter.size(0) != rightFilter.size(1))
		return leftFilter.mm(direction.mm(rightFilter)).mm(rightFilter.t());
	return leftFilter.mm(direction).mm(rightFilter);
}

void WienerAdam::Incorporate(Statistics& statistics, const Tensor& sample, bool matrix) const {
	// Every update makes new tensors, because a background refresh works on a copy that shares the live statistics' storage.
	if (matrix) {
		const int64_t countA = (statistics.samples + 1) / 2, countB = statistics.samples / 2;

		if (statistics.samples == 0) {
			statistics.meanA = torch::zeros_like(sample);
			statistics.meanB = torch::zeros_like(sample);
			statistics.leftNoise = torch::zeros({sample.size(0), sample.size(0)}, sample.options());
			statistics.rightNoise = torch::zeros({sample.size(1), sample.size(1)}, sample.options());
			statistics.noiseEnergy = torch::zeros({}, sample.options().dtype(torch::kDouble));
		} else {
			Tensor mean = statistics.meanA / BiasCorrection(_halfBeta, countA);
			if (countB > 0)
				mean = (mean + statistics.meanB / BiasCorrection(_halfBeta, countB)) * 0.5;

			const Tensor residual = sample - mean;
			statistics.leftNoise = statistics.leftNoise.mul(_beta).add_(residual.mm(residual.t()), 1 - _beta);
			statistics.rightNoise = statistics.rightNoise.mul(_beta).add_(residual.t().mm(residual), 1 - _beta);
			statistics.noiseEnergy = statistics.noiseEnergy.mul(_beta).add_(residual.square().sum().to(torch::kDouble), 1 - _beta);
		}

		Tensor& half = countA == countB ? statistics.meanA : statistics.meanB;
		half = half.mul(_halfBeta).add_(sample, 1 - _halfBeta);
	} else {
		if (statistics.samples == 0) {
			statistics.meanA = torch::zeros_like(sample);
			statistics.variance = torch::zeros_like(sample);
		} else {
			const Tensor residual = sample - statistics.meanA / BiasCorrection(_beta, statistics.samples);
			statistics.variance = statistics.variance.mul(_beta).addcmul_(residual, residual, 1 - _beta);
		}

		statistics.meanA = statistics.meanA.mul(_beta).add_(sample, 1 - _beta);
	}

	++statistics.samples;
}

WienerAdam::Noise WienerAdam::CorrectedNoise(const Statistics& statistics) const {
	const double correction = BiasCorrection(_beta, statistics.samples - 1);
	return {
		(statistics.leftNoise / correction).to(torch::kDouble),
		(statistics.rightNoise / correction).to(torch::kDouble),
		statistics.noiseEnergy / correction,
	};
}

void WienerAdam::RefreshFilters(std::span<Refresh* const> matrices, std::span<Refresh* const> vectors) const {
	// A matrix past warm-up, with its halves in FP64 and whether each half's sample count moved since its directions were computed.
	struct Ready {
		Refresh* refresh;
		Tensor a, b;
		bool staleA, staleB;
	};

	std::vector<Ready> ready;
	std::vector<Tensor> hostInputs, energies;

	for (Refresh* refresh : matrices) {
		const Statistics& statistics = refresh->statistics;
		const int64_t countA = (statistics.samples + 1) / 2, countB = statistics.samples / 2;
		if (countB < _config.warmup)
			continue;

		const Ready& entry = ready.emplace_back(
			refresh,
			(statistics.meanA / BiasCorrection(_halfBeta, countA)).to(torch::kDouble),
			(statistics.meanB / BiasCorrection(_halfBeta, countB)).to(torch::kDouble),
			statistics.directionsA.count != countA,
			statistics.directionsB.count != countB
		);
		energies.push_back(statistics.noiseEnergy);

		if (entry.staleA)
			hostInputs.push_back(SmallGram(entry.a));
		if (entry.staleB)
			hostInputs.push_back(SmallGram(entry.b));
	}

	// cuSOLVER takes milliseconds for each small FP64 eigendecomposition and waits for it to finish.
	// The host LAPACK is about three times faster, and one copy each way moves every Gram matrix.
	// The energies that decide whether a filter is ready ride along.
	const size_t gramCount = hostInputs.size();
	hostInputs.insert(hostInputs.end(), energies.begin(), energies.end());
	HostCopy copy(hostInputs, _copyStream);

	// Work that doesn't need the decompositions fills the copy's wait: the vectors, and the halves whose directions are kept.
	for (Refresh* vector : vectors)
		RefreshVector(*vector);

	std::vector<Noise> noises;

	for (const Ready& entry : ready) {
		Refresh& refresh = *entry.refresh;
		const Statistics& statistics = refresh.statistics;
		const int64_t countA = (statistics.samples + 1) / 2, countB = statistics.samples / 2;
		const Noise& noise = noises.emplace_back(CorrectedNoise(statistics));

		if (!entry.staleA)
			refresh.basisA = EstimateBasis(statistics.directionsA, entry.b, EffectiveCount(_halfBeta, countB), noise);
		if (!entry.staleB)
			refresh.basisB = EstimateBasis(statistics.directionsB, entry.a, EffectiveCount(_halfBeta, countA), noise);
	}

	hostInputs = copy.Wait();

	// Eigenvalues first, then eigenvectors, in the order of the stale halves.
	std::vector<Tensor> spectra(2 * gramCount);
	for (size_t i = 0; i < gramCount; ++i)
		std::tie(spectra[i], spectra[gramCount + i]) = at::linalg_eigh(hostInputs[i]);

	if (gramCount > 0)
		spectra = Upload(spectra, ready.front().a.device());

	size_t gram = 0;
	const auto decompose = [&](Directions& directions, const Tensor& matrix, int64_t count) {
		const Tensor& vectors = spectra[gramCount + gram];
		const Tensor singular = spectra[gram].clamp_min(0).sqrt();
		const Tensor valid = singular > 1e-7 * singular.max().clamp_min(1e-300);
		const Tensor inverse = valid / (singular + valid.logical_not());
		directions.left = IsWide(matrix) ? vectors * valid : matrix.mm(vectors) * inverse;
		directions.right = IsWide(matrix) ? matrix.t().mm(vectors) * inverse : vectors * valid;
		directions.valid = valid;
		directions.count = count;
		++gram;
	};

	for (size_t i = 0; i < ready.size(); ++i) {
		const Ready& entry = ready[i];
		Refresh& refresh = *entry.refresh;
		Statistics& statistics = refresh.statistics;
		const int64_t countA = (statistics.samples + 1) / 2, countB = statistics.samples / 2;

		if (entry.staleA) {
			decompose(statistics.directionsA, entry.a, countA);
			refresh.basisA = EstimateBasis(statistics.directionsA, entry.b, EffectiveCount(_halfBeta, countB), noises[i]);
		}

		if (entry.staleB) {
			decompose(statistics.directionsB, entry.b, countB);
			refresh.basisB = EstimateBasis(statistics.directionsB, entry.a, EffectiveCount(_halfBeta, countA), noises[i]);
		}

		// A filter stays off until the noise statistics hold some energy.
		if (hostInputs[gramCount + i].item<double>() <= 0)
			refresh.basisA = refresh.basisB = Basis();
	}
}

void WienerAdam::RefreshVector(Refresh& refresh) const {
	const Statistics& statistics = refresh.statistics;
	if (statistics.samples - 1 < _config.warmup)
		return;

	const Tensor mean = statistics.meanA / BiasCorrection(_beta, statistics.samples);
	const Tensor variance = (statistics.variance / BiasCorrection(_beta, statistics.samples - 1)).clamp_min(1e-30);
	const Tensor ratio = (mean.square() - variance / EffectiveCount(_beta, statistics.samples)).clamp_min(0) / variance;
	refresh.coordinateGain = Gain(ratio, _momentumCount);
}

void WienerAdam::Prepare(std::span<Refresh> refreshes) const {
	if (refreshes.empty())
		return;

	std::vector<Refresh*> matrices, vectors;

	for (Refresh& refresh : refreshes) {
		if (refresh.sample.defined())
			Incorporate(refresh.statistics, refresh.sample.to(torch::kFloat), refresh.matrix);
		(refresh.matrix ? matrices : vectors).push_back(&refresh);
	}

	RefreshFilters(matrices, vectors);

	// Filters that a captured step reads already exist in the parameter's precision.
	// Matching it here lets commit copy into them in one batch.
	for (Refresh* matrix : matrices) {
		const Tensor& parameter = _parameters[matrix->index];
		if (!parameter.is_cuda() || !matrix->basisA.leftFilter.defined())
			continue;

		for (Basis* basis : {&matrix->basisA, &matrix->basisB}) {
			basis->leftFilter = basis->leftFilter.to(parameter.scalar_type());
			basis->rightFilter = basis->rightFilter.to(parameter.scalar_type());
		}
	}
}
