#include <RocketForgeInference/Networks/Encoders/EncoderPlan.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <limits>
#include <stdexcept>

using namespace RocketForge;
using namespace RocketForge::Entity;

namespace {
	const EnumNames<Tokens> TOKENS = {{
		{Tokens::Self, "Self"},
		{Tokens::Field, "Field"},
		{Tokens::All, "All"},
		{Tokens::InputEntities, "InputEntities"},
		{Tokens::InputEntitiesAndPads, "InputEntitiesAndPads"},
	}};
	const EnumNames<Norm> NORMS = {{
		{Norm::Pre, "Pre"},
		{Norm::Post, "Post"},
		{Norm::None, "None"},
	}};
	const EnumNames<KeyNorm> KEY_NORMS = {{
		{KeyNorm::None, "None"},
		{KeyNorm::PerHead, "PerHead"},
	}};
	const EnumNames<Gate> GATES = {{
		{Gate::None, "None"},
		{Gate::DoubleSigmoid, "DoubleSigmoid"},
	}};
	const EnumNames<GroupKind> GROUPS = {{
		{GroupKind::Self, "Self"},
		{GroupKind::Ball, "Ball"},
		{GroupKind::Cars, "Cars"},
		{GroupKind::Pads, "Pads"},
	}};
	const EnumNames<Layer::Kind> LAYERS = {{
		{Layer::Kind::SelfAttention, "SelfAttention"},
		{Layer::Kind::CrossAttention, "CrossAttention"},
		{Layer::Kind::FeedForward, "FeedForward"},
		{Layer::Kind::Normalize, "Normalize"},
	}};
	const EnumNames<Readout::Kind> READOUTS = {{
		{Readout::Kind::Self, "Self"},
		{Readout::Kind::Mean, "Mean"},
		{Readout::Kind::Min, "Min"},
		{Readout::Kind::Max, "Max"},
		{Readout::Kind::Sum, "Sum"},
		{Readout::Kind::Attention, "Attention"},
	}};

	void Integer(JsonArchive& ar, const char* key, int& value) {
		if (ar.IsLoading() && ar.Contains(key)) {
			const auto& raw = ar.RawLoad()->at(key);

			if (!raw.is_number_integer() || raw < 0 || raw > std::numeric_limits<int>::max()) {
				ar.FieldError(key, "must be a nonnegative integer");
				return;
			}
		}

		ar.Field(key, value);
	}

	bool Live(Tokens group) {
		return group == Tokens::Self || group == Tokens::Field || group == Tokens::All;
	}
}

Block::Block(SelfAttention op) :
		steps{{.kind = Layer::Kind::SelfAttention, .target = op.tokens, .heads = op.heads, .options = op.options}} {
}

Block::Block(CrossAttention op) :
		steps{
			{.kind = Layer::Kind::CrossAttention,
			 .target = op.query,
			 .memory = op.memory,
			 .heads = op.heads,
			 .keyNorm = op.keyNorm,
			 .gate = op.gate,
			 .options = op.options}
		} {
}

Block::Block(FeedForward op) :
		steps{
			{.kind = Layer::Kind::FeedForward, .target = op.tokens, .hidden = op.hidden, .activation = op.activation, .options = op.options}
		} {
}

Block::Block(Normalize op) : steps{{.kind = Layer::Kind::Normalize, .target = op.tokens, .options = {.affine = op.affine}}} {
}

Block::Block(TransformerBlock op) :
		Block{SelfAttention{op.tokens, op.heads, op.options}, FeedForward{op.tokens, op.hidden, op.activation, op.options}} {
}

Block::Block(std::initializer_list<Block> blocks) {
	for (const auto& block : blocks)
		steps.insert(steps.end(), block.steps.begin(), block.steps.end());
}

Block RocketForge::Entity::Repeat(int count, const Block& block) {
	if (count < 0)
		throw std::invalid_argument("Encoder repeat count must be nonnegative");
	Block result;
	for (int i = 0; i < count; ++i)
		result.steps.insert(result.steps.end(), block.steps.begin(), block.steps.end());
	return result;
}

void TokenGroup::Serialize(JsonArchive& ar) {
	ar.EnumField("kind", kind, GROUPS);
	Integer(ar, "count", count);
	Integer(ar, "features", features);
}

void TokenInput::Serialize(JsonArchive& ar) {
	ar.Field("groups", groups);
	Integer(ar, "embedding_hidden", embeddingHidden);
	ar.Field("boost_pad_tokens", boostPadTokens);

	// Written only when set, so plans without it keep the saved form, and the setup hash, of existing segments.
	if (ar.IsLoading() || bigPadTokens)
		ar.Field("big_pad_tokens", bigPadTokens);
}

void Layer::Serialize(JsonArchive& ar) {
	if (ar.IsLoading() && !ar.Contains("op"))
		ar.FieldError("op", "each layer requires an op");
	ar.EnumField("op", kind, LAYERS);
	ar.EnumField("target", target, TOKENS);
	ar.Field("affine", options.affine);
	if (kind == Kind::Normalize)
		return;
	ar.EnumField("norm", options.norm, NORMS);
	ar.Field("residual", options.residual);

	if (kind == Kind::FeedForward) {
		Integer(ar, "hidden", hidden);
		ar.EnumField("activation", activation, MODEL_ACTIVATION_NAMES);
	} else {
		Integer(ar, "heads", heads);

		if (kind == Kind::CrossAttention) {
			ar.EnumField("memory", memory, TOKENS);
			ar.EnumField("key_norm", keyNorm, KEY_NORMS);
			ar.EnumField("gate", gate, GATES);
		}
	}
}

void Readout::Serialize(JsonArchive& ar) {
	if (ar.IsLoading() && !ar.Contains("op"))
		ar.FieldError("op", "each readout requires an op");
	ar.EnumField("op", kind, READOUTS);
	if (kind != Kind::Self)
		ar.EnumField("tokens", tokens, TOKENS);
	if (kind == Kind::Attention)
		Integer(ar, "heads", heads);
}

void EncoderPlan::Serialize(JsonArchive& ar) {
	int version = 1;
	Integer(ar, "version", version);
	if (ar.IsLoading() &&
		(version != 1 || !ar.Contains("version") || !ar.Contains("width") || !ar.Contains("layers") || !ar.Contains("readout")))
		ar.ObjectError("expected a version 1 encoder with width, layers and readout");
	if (ar.IsLoading() && ar.Contains("input") && !ar.RawLoad()->at("input").is_object())
		ar.FieldError("input", "expected a token input object");
	ar.Field("input", input);
	Integer(ar, "width", width);
	ar.Field("layers", layers.steps);
	ar.Field("readout", readout);

	if (ar.IsLoading()) {
		try {
			Validate();
		} catch (const std::invalid_argument& error) {
			ar.ObjectError(error.what());
		}
	}
}

int EncoderPlan::OutputWidth() const {
	if (width <= 0 || readout.empty() || readout.size() > std::numeric_limits<int>::max() / width)
		throw std::invalid_argument("Encoder needs a positive representable readout width");
	return width * static_cast<int>(readout.size());
}

int EncoderPlan::NormalizedPrefix() const {
	if (input.groups.empty())
		return RocketForge::EntityObsLayout::CARS_BEGIN;
	if (input.groups.size() < 2 || input.groups[0].features <= 0 || input.groups[1].features <= 0 ||
		int64_t(input.groups[0].features) + input.groups[1].features > std::numeric_limits<int>::max())
		throw std::invalid_argument("Invalid controlled car and ball dimensions");
	return input.groups[0].features + input.groups[1].features;
}

void EncoderPlan::Validate() const {
	OutputWidth();
	const auto& groups = input.groups;
	if (input.embeddingHidden < 0 || (input.SeparatesPads() && !groups.empty()) || (input.boostPadTokens && input.bigPadTokens))
		throw std::invalid_argument("Invalid token embedding width or stock pad selection");

	if (!groups.empty()) {
		if (groups.size() < 2 || groups[0].kind != GroupKind::Self || groups[1].kind != GroupKind::Ball)
			throw std::invalid_argument("Packed tokens must start with Self and Ball");
		int64_t packed = 0;

		for (size_t i = 0; i < groups.size(); ++i) {
			const auto& group = groups[i];
			if (!GROUPS.NameOf(group.kind) || group.features < 1 || group.count < 1 || (i < 2 && group.count != 1) ||
				(i >= 2 && (group.kind < GroupKind::Cars || group.kind < groups[i - 1].kind)))
				throw std::invalid_argument("Expected one Self, one Ball, then car groups and pad groups with positive dimensions");
			packed += int64_t(group.count) * group.features + (group.kind == GroupKind::Cars ? group.count : 0);
			if (packed > std::numeric_limits<int>::max())
				throw std::invalid_argument("Packed entity observation is too wide");
		}
	}

	auto checkHeads = [this](int heads) {
		if (heads < 1 || width % heads)
			throw std::invalid_argument("Attention head count must be positive and divide the encoder width");
	};

	for (const auto& op : layers.steps) {
		if (!Live(op.target) || !LAYERS.NameOf(op.kind) || !NORMS.NameOf(op.options.norm))
			throw std::invalid_argument("Invalid encoder operation, target or normalization");
		if (op.kind == Layer::Kind::FeedForward && (op.hidden < 1 || !MODEL_ACTIVATION_NAMES.NameOf(op.activation)))
			throw std::invalid_argument("Invalid encoder feed-forward width or activation");
		if (op.kind == Layer::Kind::SelfAttention || op.kind == Layer::Kind::CrossAttention)
			checkHeads(op.heads);
		if (op.kind == Layer::Kind::CrossAttention &&
			(!TOKENS.NameOf(op.memory) || !KEY_NORMS.NameOf(op.keyNorm) || !GATES.NameOf(op.gate)))
			throw std::invalid_argument("Invalid cross-attention memory, key normalization or gate");
	}

	for (const auto& pool : readout) {
		if (!READOUTS.NameOf(pool.kind) || !Live(pool.tokens))
			throw std::invalid_argument("Readout requires a live token group");
		if (pool.kind == Readout::Kind::Attention)
			checkHeads(pool.heads);
	}
}

std::string EncoderPlan::Identity() const {
	nlohmann::json saved;
	JsonSave(*this, saved);
	return saved.dump();
}
