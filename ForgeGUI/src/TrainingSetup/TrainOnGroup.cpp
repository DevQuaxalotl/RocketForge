#include "TrainOnGroup.h"
#include "ParamTesting/ParamTestOverrideEditor.h"
#include "ThemeUtils.h"
#include "WheelEventFilter.h"

#include <ForgeTraining.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <TrainingSetup/HyperparameterOverrides.h>
#include <TrainingStage.h>

#include <QComboBox>
#include <QGridLayout>
#include <QLabel>
#include <QLineEdit>
#include <QShowEvent>
#include <QSignalBlocker>
#include <QStringList>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <exception>
#include <iterator>
#include <memory>
#include <string>
#include <utility>

using RocketForge::WeightedTeamSize;
using RocketForgeTraining::StageParameterOverride;
using RocketForgeTraining::StageParameterOverrideKind;

namespace {
	constexpr const char* OverrideGroup = "Environment";
	constexpr const char* TeamSizesOverride = "Team Sizes";
	constexpr const char* GameModeOverride = "Game Mode";
	constexpr const char* MaxTeamSizeOverride = "Max Team Size";

	/** Marks the picker's last item, which opens a text field instead of naming a value. */
	constexpr const char* CustomMixData = "custom";

	/** The sizes the picker names when the agent's own maximum is unknown. */
	constexpr int UsualMaxTeamSize = 3;

	constexpr int PickerMinimumWidth = 260;

	bool IsEnvironmentOverride(const StageParameterOverride& override, const std::string& name) {
		return override.kind == StageParameterOverrideKind::Hyperparameter && override.group == OverrideGroup && override.name == name;
	}

	bool HasPicker(const StageParameterOverride& override) {
		return IsEnvironmentOverride(override, TeamSizesOverride) || IsEnvironmentOverride(override, GameModeOverride);
	}

	/** The mix in the override's own syntax, without weights when they are all equal. */
	QString FormatTeamSizes(const std::vector<WeightedTeamSize>& teamSizes) {
		const bool equalWeights = std::all_of(teamSizes.begin(), teamSizes.end(), [&](const WeightedTeamSize& teamSize) {
			return teamSize.weight == teamSizes.front().weight;
		});

		QStringList parts;

		for (const WeightedTeamSize& teamSize : teamSizes) {
			QString part = QString("%1v%2").arg(teamSize.teamSizeA).arg(teamSize.teamSizeB);
			if (!equalWeights)
				part += QString(" x%1").arg(teamSize.weight);

			parts << part;
		}

		return parts.join(", ");
	}

	QString StageDefaultLabel(const QString& value) {
		return value.isEmpty() ? QString("Stage default") : QString("Stage default (%1)").arg(value);
	}

	/** The stage with only the given overrides; null when it can't be built, such as for a name that isn't registered. */
	std::unique_ptr<RocketForge::TrainingStage> TryCreateStage(
		const QString& agentName,
		const QString& stageName,
		const std::vector<StageParameterOverride>& overrides
	) {
		RocketForgeTraining::StageSettings settings;
		settings.stageName = stageName.toStdString();
		settings.parameterOverrides = overrides;

		try {
			return RocketForgeTraining::CreateTrainingStage(agentName.toStdString(), settings.stageName, {}, settings);
		} catch (const std::exception&) {
			return nullptr;
		}
	}
}

TrainOnGroup::TrainOnGroup(QWidget* parent) : QGroupBox("Train On", parent) {
	setObjectName("stageTrainOnGroup");
	auto* layout = new QVBoxLayout(this);
	auto* pickers = new QGridLayout();

	m_teamSizesCombo = new QComboBox(this);
	m_teamSizesCombo->setToolTip("The match sizes this segment trains on. Stage default uses the ones the training stage sets.");
	m_customTeamSizesEdit = new QLineEdit(this);
	m_customTeamSizesEdit->setMinimumWidth(PickerMinimumWidth);
	m_customTeamSizesEdit->setPlaceholderText("1v1 x1, 2v2 x0.5");
	m_customTeamSizesEdit->setToolTip("Match sizes separated by commas. The number after x weights how much training time a size gets.");
	m_teamSizesErrorLabel = new QLabel(this);
	m_teamSizesErrorLabel->setObjectName("teamSizesError");
	m_teamSizesErrorLabel->setWordWrap(true);

	m_gameModeCombo = new QComboBox(this);
	m_gameModeCombo->setToolTip("The game mode this segment trains on. Stage default uses the agent's own mode.");

	auto* wheelFilter = new WheelEventFilter(this);

	for (QComboBox* combo : {m_teamSizesCombo, m_gameModeCombo}) {
		combo->setMinimumWidth(PickerMinimumWidth);
		combo->setFocusPolicy(Qt::StrongFocus);
		combo->installEventFilter(wheelFilter);
	}

	const int columnAfterFields = 3;
	pickers->addWidget(new QLabel("Team sizes:", this), 0, 0);
	pickers->addWidget(m_teamSizesCombo, 0, 1);
	pickers->addWidget(m_customTeamSizesEdit, 0, 2);
	pickers->addWidget(m_teamSizesErrorLabel, 1, 1, 1, 2);
	pickers->addWidget(new QLabel("Game mode:", this), 2, 0);
	pickers->addWidget(m_gameModeCombo, 2, 1);
	pickers->setColumnStretch(columnAfterFields, 1);
	layout->addLayout(pickers);

	m_otherOverridesButton = new QToolButton(this);
	m_otherOverridesButton->setObjectName("moreOverridesButton");
	m_otherOverridesButton->setCheckable(true);
	m_otherOverridesButton->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
	m_otherOverridesButton->setToolTip("Change reward weights and hyperparameters for this segment only");
	layout->addWidget(m_otherOverridesButton);

	m_otherOverridesPanel = new QWidget(this);
	m_otherOverridesLayout = new QVBoxLayout(m_otherOverridesPanel);
	m_otherOverridesLayout->setContentsMargins(0, 0, 0, 0);
	const QString rewardNoteText = "A reward override is one number that replaces the reward's weight for every team size.";
	auto* rewardNote = new QLabel(rewardNoteText, m_otherOverridesPanel);
	rewardNote->setProperty(ForgeGUI::TextRoleProperty, "muted");
	rewardNote->setWordWrap(true);
	m_otherOverridesLayout->addWidget(rewardNote);
	m_otherOverridesPanel->hide();
	layout->addWidget(m_otherOverridesPanel);

	connect(m_teamSizesCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, &TrainOnGroup::OnTeamSizesPicked);
	connect(m_customTeamSizesEdit, &QLineEdit::textChanged, this, [this](const QString& text) {
		const QString error = TeamSizesError(text);
		m_teamSizesErrorLabel->setText(error);
		m_teamSizesErrorLabel->setVisible(!error.isEmpty());
	});
	connect(m_customTeamSizesEdit, &QLineEdit::editingFinished, this, &TrainOnGroup::OnCustomTeamSizesEdited);
	connect(m_gameModeCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
		SetOverrideValue(GameModeOverride, m_gameModeCombo->currentData().toString());

		// A stage may pick its team sizes from the mode, which changes what "Stage default" stands for.
		LoadStageDefaults();
		RefreshPickers();
		emit OverridesChanged();
	});
	connect(m_otherOverridesButton, &QToolButton::toggled, this, [this](bool open) {
		m_otherOverridesPanel->setVisible(open);
		RebuildEditor();
		RefreshOtherOverridesButton();
	});

	RefreshPickers();
	RefreshOtherOverridesButton();
}

void TrainOnGroup::SetStage(const QString& agentName, const QString& stageName) {
	if (m_agentName == agentName && m_stageName == stageName)
		return;

	m_agentName = agentName;
	m_stageName = stageName;
	m_defaults = {};
	m_defaultsStale = true;
	RefreshIfVisible();
}

void TrainOnGroup::SetOverrides(const std::vector<StageParameterOverride>& overrides) {
	m_overrides = overrides;
	m_defaultsStale = true;
	RefreshPickers();
	RefreshOtherOverridesButton();
	RefreshIfVisible();
}

const std::vector<StageParameterOverride>& TrainOnGroup::Overrides() const {
	return m_overrides;
}

void TrainOnGroup::SetReadOnly(bool readOnly) {
	m_readOnly = readOnly;
	m_teamSizesCombo->setEnabled(!readOnly);
	m_customTeamSizesEdit->setEnabled(!readOnly);
	m_gameModeCombo->setEnabled(!readOnly);

	if (m_editor)
		m_editor->setEnabled(!readOnly);
}

QString TrainOnGroup::Summary() const {
	QStringList parts;

	for (const char* name : {GameModeOverride, TeamSizesOverride}) {
		const QString value = OverrideValue(name);
		if (!value.isEmpty())
			parts << value;
	}

	const int others = static_cast<int>(OtherOverrides().size());
	if (others > 0)
		parts << QString("%1 override%2").arg(others).arg(others == 1 ? "" : "s");

	return parts.join(QString::fromUtf8(" \xc2\xb7 "));
}

void TrainOnGroup::showEvent(QShowEvent* event) {
	QGroupBox::showEvent(event);
	RefreshIfVisible();
}

QString TrainOnGroup::OverrideValue(const char* name) const {
	// The last of several entries written by hand is the one that takes effect.
	const auto found = std::find_if(m_overrides.rbegin(), m_overrides.rend(), [name](const StageParameterOverride& override) {
		return IsEnvironmentOverride(override, name);
	});

	return found == m_overrides.rend() ? QString() : QString::fromStdString(found->value).trimmed();
}

void TrainOnGroup::SetOverrideValue(const char* name, const QString& value) {
	const auto found = std::find_if(m_overrides.begin(), m_overrides.end(), [name](const StageParameterOverride& override) {
		return IsEnvironmentOverride(override, name);
	});

	// Later entries of the same name would override this one, so only the first stays.
	const auto isRepeat = [name](const StageParameterOverride& override) { return IsEnvironmentOverride(override, name); };

	if (found != m_overrides.end())
		m_overrides.erase(std::remove_if(std::next(found), m_overrides.end(), isRepeat), m_overrides.end());

	if (value.isEmpty()) {
		if (found != m_overrides.end())
			m_overrides.erase(found);

		return;
	}

	if (found != m_overrides.end()) {
		found->value = value.toStdString();
		return;
	}

	StageParameterOverride override;
	override.kind = StageParameterOverrideKind::Hyperparameter;
	override.group = OverrideGroup;
	override.name = name;
	override.value = value.toStdString();
	m_overrides.push_back(std::move(override));
}

std::vector<StageParameterOverride> TrainOnGroup::OtherOverrides() const {
	std::vector<StageParameterOverride> others = m_overrides;
	std::erase_if(others, HasPicker);
	return others;
}

int TrainOnGroup::MaxTeamSize() const {
	bool valid = false;
	const int overridden = OverrideValue(MaxTeamSizeOverride).toInt(&valid);
	return valid && overridden > 0 ? overridden : m_defaults.maxTeamSize;
}

QString TrainOnGroup::TeamSizesError(const QString& text) const {
	std::vector<WeightedTeamSize> parsed;
	std::string error;
	if (!RocketForge::TryParseWeightedTeamSizes(text.toStdString(), parsed, &error))
		return "Team sizes: " + QString::fromStdString(error);

	const int maxTeamSize = MaxTeamSize();

	for (const WeightedTeamSize& teamSize : parsed) {
		if (maxTeamSize > 0 && std::max(teamSize.teamSizeA, teamSize.teamSizeB) > maxTeamSize) {
			return QString("%1v%2 is larger than the agent's Max Team Size of %3.")
				.arg(teamSize.teamSizeA)
				.arg(teamSize.teamSizeB)
				.arg(maxTeamSize);
		}
	}

	return {};
}

void TrainOnGroup::LoadStageDefaults() {
	m_defaults = {};
	m_defaultsStale = false;

	const std::unique_ptr<RocketForge::TrainingStage> stage = TryCreateStage(m_agentName, m_stageName, {});
	if (!stage || !stage->agent)
		return;

	m_defaults.gameMode = QString::fromStdString(RocketForge::FormatGameModeName(stage->agent->gameMode));
	m_defaults.teamSizes = stage->GetWeightedTeamSizes();
	m_defaults.maxTeamSize = stage->agent->maxTeamSize;

	std::vector<StageParameterOverride> modeOverride = m_overrides;
	std::erase_if(modeOverride, [](const StageParameterOverride& override) { return !IsEnvironmentOverride(override, GameModeOverride); });
	if (modeOverride.empty())
		return;

	if (const std::unique_ptr<RocketForge::TrainingStage> inMode = TryCreateStage(m_agentName, m_stageName, modeOverride)) {
		m_defaults.teamSizes = inMode->GetWeightedTeamSizes();
		m_defaults.maxTeamSize = inMode->agent->maxTeamSize;
	}
}

void TrainOnGroup::RefreshIfVisible() {
	// Building a stage is too slow to do for every collapsed row of a long queue.
	if (!isVisible() || !m_defaultsStale)
		return;

	LoadStageDefaults();
	RefreshPickers();
	RebuildEditor();
}

void TrainOnGroup::RefreshPickers() {
	{
		const QSignalBlocker blocker(m_gameModeCombo);
		m_gameModeCombo->clear();
		m_gameModeCombo->addItem(StageDefaultLabel(m_defaults.gameMode), QString());
		for (const auto& [mode, name] : RocketForge::GAME_MODE_NAMES.entries)
			m_gameModeCombo->addItem(QString::fromStdString(name), QString::fromStdString(name));

		const QString gameMode = OverrideValue(GameModeOverride);
		int index = m_gameModeCombo->findData(gameMode, Qt::UserRole, Qt::MatchFixedString);

		// A name written by hand stays visible, so the Start check's error about it makes sense.
		if (index < 0) {
			index = m_gameModeCombo->count();
			m_gameModeCombo->addItem(gameMode, gameMode);
		}

		m_gameModeCombo->setCurrentIndex(index);
	}

	const QSignalBlocker blocker(m_teamSizesCombo);
	const int maxTeamSize = MaxTeamSize();
	const int offeredSizes = maxTeamSize > 0 ? maxTeamSize : UsualMaxTeamSize;

	m_teamSizesCombo->clear();
	m_teamSizesCombo->addItem(StageDefaultLabel(FormatTeamSizes(m_defaults.teamSizes)), QString());

	for (int size = 1; size <= offeredSizes; ++size) {
		const QString matchup = QString("%1v%1").arg(size);
		m_teamSizesCombo->addItem(matchup, matchup);
	}

	m_teamSizesCombo->addItem("Custom mix...", QString(CustomMixData));

	const QString teamSizes = OverrideValue(TeamSizesOverride);
	const int index = m_teamSizesCombo->findData(teamSizes, Qt::UserRole, Qt::MatchFixedString);
	const bool custom = index < 0;
	m_teamSizesCombo->setCurrentIndex(custom ? m_teamSizesCombo->count() - 1 : index);
	RefreshCustomEdit(custom, teamSizes);
}

void TrainOnGroup::RefreshCustomEdit(bool custom, const QString& text) {
	const QSignalBlocker blocker(m_customTeamSizesEdit);
	m_customTeamSizesEdit->setText(custom ? text : QString());
	m_customTeamSizesEdit->setVisible(custom);

	const QString error = custom ? TeamSizesError(text) : QString();
	m_teamSizesErrorLabel->setText(error);
	m_teamSizesErrorLabel->setVisible(!error.isEmpty());
}

void TrainOnGroup::RefreshOtherOverridesButton() {
	m_otherOverridesButton->setArrowType(m_otherOverridesButton->isChecked() ? Qt::DownArrow : Qt::RightArrow);
	m_otherOverridesButton->setText(QString("More overrides (%1)").arg(OtherOverrides().size()));
}

void TrainOnGroup::RebuildEditor() {
	delete m_editor;
	m_editor = nullptr;

	if (!m_otherOverridesButton->isChecked())
		return;

	std::vector<OverrideChoice> choices = BuildOverrideChoices(m_agentName, {m_stageName});
	std::erase_if(choices, [](const OverrideChoice& choice) {
		return choice.kind == StageParameterOverrideKind::Hyperparameter && choice.group == OverrideGroup &&
			(choice.name == TeamSizesOverride || choice.name == GameModeOverride);
	});

	m_editor = new ParamTestOverrideEditor(std::move(choices), OtherOverrides(), m_otherOverridesPanel);
	m_editor->setEnabled(!m_readOnly);
	m_otherOverridesLayout->addWidget(m_editor);
	connect(m_editor, &ParamTestOverrideEditor::OverridesChanged, this, &TrainOnGroup::OnOtherOverridesChanged);
}

void TrainOnGroup::OnTeamSizesPicked() {
	const QString picked = m_teamSizesCombo->currentData().toString();

	if (picked != CustomMixData) {
		SetOverrideValue(TeamSizesOverride, picked);
		RefreshCustomEdit(false, {});
		emit OverridesChanged();
		return;
	}

	// The mix starts from what the row trains now, so it is valid before the user edits it.
	const QString current = OverrideValue(TeamSizesOverride);
	const QString mix = current.isEmpty() ? FormatTeamSizes(m_defaults.teamSizes) : current;
	SetOverrideValue(TeamSizesOverride, mix);
	RefreshCustomEdit(true, mix);
	m_customTeamSizesEdit->setFocus();
	emit OverridesChanged();
}

void TrainOnGroup::OnCustomTeamSizesEdited() {
	const QString mix = m_customTeamSizesEdit->text().trimmed();
	if (mix == OverrideValue(TeamSizesOverride))
		return;

	SetOverrideValue(TeamSizesOverride, mix);
	if (mix.isEmpty())
		RefreshPickers();

	emit OverridesChanged();
}

void TrainOnGroup::OnOtherOverridesChanged() {
	std::erase_if(m_overrides, [](const StageParameterOverride& override) { return !HasPicker(override); });
	m_overrides.insert(m_overrides.end(), m_editor->Overrides().begin(), m_editor->Overrides().end());

	// A Max Team Size override changes which team sizes the picker offers.
	RefreshPickers();
	RefreshOtherOverridesButton();
	emit OverridesChanged();
}
