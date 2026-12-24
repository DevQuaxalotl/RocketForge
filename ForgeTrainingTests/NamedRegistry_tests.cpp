#include <gtest/gtest.h>

#include <RocketForgeInference/Core/NamedRegistry.h>

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
	using ScaleFactory = std::function<int(int)>;

	// Each test uses its own registry type, so its table starts empty whatever else the process registered.
	struct LookupRegistry : RocketForge::NamedRegistry<LookupRegistry, ScaleFactory> {
		static constexpr const char* KIND = "lookup entry";
	};

	struct ListingRegistry : RocketForge::NamedRegistry<ListingRegistry, ScaleFactory> {
		static constexpr const char* KIND = "listing entry";
	};

	struct DuplicateRegistry : RocketForge::NamedRegistry<DuplicateRegistry, ScaleFactory> {
		static constexpr const char* KIND = "duplicate entry";
	};

	struct ReplaceRegistry : RocketForge::NamedRegistry<ReplaceRegistry, ScaleFactory> {
		static constexpr const char* KIND = "replace entry";
	};

	struct MacroRegistry : RocketForge::NamedRegistry<MacroRegistry, ScaleFactory> {
		static constexpr const char* KIND = "macro entry";
	};
}

ROCKETFORGE_REGISTER_NAMED(MacroRegistry, "triple", [](int value) { return value * 3; })

TEST(NamedRegistry, CreateCallsTheFactoryRegisteredUnderTheName) {
	LookupRegistry::Register("double", [](int value) { return value * 2; });
	LookupRegistry::Register("negate", [](int value) { return -value; });

	EXPECT_EQ(LookupRegistry::Create("double", 5), 10);
	EXPECT_EQ(LookupRegistry::Create("negate", 5), -5);
}

TEST(NamedRegistry, CreateThrowsNamingTheKindForAnUnknownName) {
	LookupRegistry::RegisterOrReplace("known", [](int value) { return value; });

	try {
		LookupRegistry::Create("missing", 1);
		FAIL() << "Create returned for an unregistered name";
	} catch (const std::runtime_error& error) {
		EXPECT_EQ(std::string(error.what()), "Unknown lookup entry: missing");
	}
}

TEST(NamedRegistry, NamesAreSortedWhateverTheRegistrationOrder) {
	ListingRegistry::Register("charlie", [](int value) { return value; });
	ListingRegistry::Register("alpha", [](int value) { return value; });
	ListingRegistry::Register("bravo", [](int value) { return value; });

	const std::vector<std::string> expected = {"alpha", "bravo", "charlie"};
	EXPECT_EQ(ListingRegistry::Names(), expected);
}

TEST(NamedRegistry, RegisterRejectsADuplicateNameAndKeepsTheFirstFactory) {
	DuplicateRegistry::Register("shared", [](int value) { return value + 1; });

	try {
		DuplicateRegistry::Register("shared", [](int value) { return value + 2; });
		FAIL() << "Register accepted a second registration of one name";
	} catch (const std::runtime_error& error) {
		const std::string message = error.what();
		EXPECT_NE(message.find("duplicate entry \"shared\""), std::string::npos) << message;
	}

	EXPECT_EQ(DuplicateRegistry::Create("shared", 0), 1);
	EXPECT_EQ(DuplicateRegistry::Names().size(), 1u);
}

TEST(NamedRegistry, RegisterOrReplaceSwapsTheFactoryForAnExistingName) {
	ReplaceRegistry::RegisterOrReplace("fixture", [](int value) { return value + 1; });
	ReplaceRegistry::RegisterOrReplace("fixture", [](int value) { return value + 2; });

	EXPECT_EQ(ReplaceRegistry::Create("fixture", 0), 2);
	EXPECT_EQ(ReplaceRegistry::Names().size(), 1u);
}

TEST(NamedRegistry, RegistrationMacroRegistersBeforeTestsRun) {
	const std::vector<std::string> expected = {"triple"};
	EXPECT_EQ(MacroRegistry::Names(), expected);
	EXPECT_EQ(MacroRegistry::Create("triple", 4), 12);
}
