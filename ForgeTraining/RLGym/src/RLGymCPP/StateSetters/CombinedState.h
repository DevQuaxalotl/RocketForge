#pragma once

#include "StateSetter.h"

#include "../Math.h"
#include "../SettingsText.h"
#include "../TypeName.h"

namespace RLGC {
	// Combine state setters with weights
	// On env reset, one of the child state setters will be chosen at random, weighted by their corresponding weight
	class CombinedState : public StateSetter {
	private:
		std::vector<StateSetter*> setters = {};
		std::vector<float> weights = {};
		std::vector<float> cumulativeWeights = {};
		float totalWeight;
		bool _usesFocusCar = true;
		bool _canStartNormalGameplay = false;
		const StateSetter* _lastResetSetter = nullptr;

	public:
		CombinedState(const std::vector<std::pair<StateSetter*, float>>& setters) {

			RG_ASSERT(!setters.empty());

			totalWeight = 0;
			for (auto& pair : setters) {
				_usesFocusCar = _usesFocusCar && pair.first->UsesFocusCar();
				_canStartNormalGameplay = _canStartNormalGameplay || (pair.second > 0 && pair.first->CanStartNormalGameplay());

				this->setters.push_back(pair.first);

				if (pair.second < 0 || isnan(pair.second) || isinf(pair.second)) {
					RG_ERR_CLOSE("CombinedState: State setter \"" << typeid(*pair.first).name() << "\" has a negative or invalid weight of " << pair.second);
				}

				weights.push_back(pair.second);
				totalWeight += pair.second;
				cumulativeWeights.push_back(totalWeight);
			}
		}

		bool UsesFocusCar() const override { return _usesFocusCar; }

		/** Answers for the children, because the mix takes a child's type only once it has reset. */
		bool CanStartNormalGameplay() const override { return _canStartNormalGameplay; }

		const StateSetter& LastResetSetter() const override { return _lastResetSetter ? *_lastResetSetter : *this; }

		/** The mix itself, so a stage that nests one notices a changed weight or child. */
		std::string DescribeSettings() const override {
			std::string text;

			for (size_t i = 0; i < setters.size(); ++i) {
				const std::string child = setters[i]->DescribeSettings();
				text += (text.empty() ? "" : ", ") + StableTypeName(typeid(*setters[i])) + " " + SettingsText({{"weight", weights[i]}});
				if (!child.empty())
					text += " (" + child + ")";
			}

			return text;
		}

		void ResetArena(Arena* arena) override {
			float f = RocketSim::Math::RandFloat(0, totalWeight);

			for (int i = 0; i < setters.size(); i++) {
				if (f <= cumulativeWeights[i]) {
					setters[i]->ResetArena(arena);
					
					// Adopt the chosen child's type AFTER its reset, so a nested CombinedState has
					// already updated its own setterType. Reading this member then yields the type
					// actually applied this reset.
					setterType = setters[i]->setterType;
					trainingFocusCarId = setters[i]->trainingFocusCarId;
					maxEpisodeSeconds = setters[i]->maxEpisodeSeconds;
					_lastResetSetter = &setters[i]->LastResetSetter();
					return;
				}
			}

			RG_ERR_CLOSE("CombinedState ran out of setters before the matching cumulative weight was found (this should never happen)");
		}
	};
}