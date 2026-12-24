#include <RocketForgeInference/Networks/Encoders/CustomEncoderConfig.h>
#include <RocketForgeInference/Networks/Encoders/EncoderRegistry.h>

using namespace RocketForge;
using nlohmann::json;

void RocketForge::CustomEncoderConfig::Serialize(JsonArchive& ar) {
	ar.RequiredField("name", name);

	if (ar.IsSaving()) {
		(*ar.Raw())["settings"] = settings;
		return;
	}

	if (!ar.Contains("settings"))
		return;

	const json& saved = ar.RawLoad()->at("settings");
	if (saved.is_object())
		settings = saved;
	else
		ar.FieldError("settings", "expected an object of encoder settings");
}

EncoderShape RocketForge::CustomEncoderConfig::Shape() const {
	return EncoderRegistry::Describe(name, settings);
}

std::string RocketForge::CustomEncoderConfig::Identity() const {
	return json{{"name", name}, {"settings", settings}}.dump();
}
