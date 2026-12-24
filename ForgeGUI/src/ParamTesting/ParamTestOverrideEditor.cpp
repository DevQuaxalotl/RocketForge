#include "ParamTestOverrideEditor.h"

#include <ForgeTraining.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <TrainingStage.h>
#include <TrainingSetup/HyperparameterOverrides.h>
#include <TrainingSetup/TrainingSetupSnapshot.h>

#include <QComboBox>
#include <QGridLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSignalBlocker>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>

#include <algorithm>
#include <exception>
#include <memory>
#include <set>
#include <utility>

using RocketForgeTraining::StageParameterOverride;
using RocketForgeTraining::StageParameterOverrideKind;

namespace
{
	constexpr int OverrideValueEditWidth = 150;

	QString OverrideKindLabel(StageParameterOverrideKind kind)
	{
		return kind == StageParameterOverrideKind::RewardWeight ? "Reward Weight" : "Hyperparameter";
	}

	QString OverrideDisplayName(const StageParameterOverride& override)
	{
		if (override.kind == StageParameterOverrideKind::RewardWeight)
			return QString::fromStdString(override.name);

		return QString::fromStdString(override.group + " / " + override.name);
	}

	bool SameTarget(const StageParameterOverride& a, const StageParameterOverride& b)
	{
		return a.kind == b.kind && a.group == b.group && a.name == b.name;
	}

	QTableWidgetItem* ReadOnlyItem(const QString& text)
	{
		auto* item = new QTableWidgetItem(text);
		item->setFlags(item->flags() & ~Qt::ItemIsEditable);
		return item;
	}

	OverrideChoice HyperparameterChoice(const RocketForge::HyperparameterOverrideSpec& spec, const QString& currentValue = {}) {
		OverrideChoice choice = {};
		choice.kind = StageParameterOverrideKind::Hyperparameter;
		choice.group = QString::fromStdString(spec.group);
		choice.name = QString::fromStdString(spec.name);
		choice.currentValue = currentValue;

		for (const std::string& allowed : spec.choices)
			choice.allowedValues << QString::fromStdString(allowed);

		return choice;
	}

	std::unique_ptr<RocketForge::TrainingStage> TryCreateStage(const QString& agentName, const QString& stageName)
	{
		RocketForgeTraining::StageSettings settings = {};
		settings.stageName = stageName.toStdString();

		try {
			return RocketForgeTraining::CreateTrainingStage(agentName.toStdString(), settings.stageName, {}, settings);
		} catch (const std::exception&) {
			return nullptr;
		}
	}
}

QString OverrideChoice::DisplayName() const
{
	const QString label = kind == StageParameterOverrideKind::RewardWeight ? name : QString("%1 / %2").arg(group, name);
	return currentValue.isEmpty() ? label : QString("%1 (current %2)").arg(label, currentValue);
}

std::vector<OverrideChoice> BuildOverrideChoices(const QString& agentName, const QStringList& stageNames)
{
	std::vector<OverrideChoice> rewards, customSettings;
	std::set<QString> rewardNames;
	std::set<const RocketForge::HyperparameterOverrideSpec*> customSpecs;
	std::vector<RocketForge::TrainingSetupParameter> firstStageParameters;
	std::optional<RocketForge::AgentSetupSnapshot> firstAgentSetup;
	bool firstStage = true;

	for (const QString& stageName : stageNames) {
		const std::unique_ptr<RocketForge::TrainingStage> stage = TryCreateStage(agentName, stageName);
		if (!stage)
			continue;

		const RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(stage.get());

		if (firstStage) {
			firstStageParameters = snapshot.hyperparameters;
			firstAgentSetup = snapshot.agentSetup;
		}

		firstStage = false;

		for (const auto& [rewardName, weight] : stage->ListRewardWeights()) {
			const QString name = QString::fromStdString(rewardName);
			if (!rewardNames.insert(name).second)
				continue;

			OverrideChoice choice = {};
			choice.kind = StageParameterOverrideKind::RewardWeight;
			choice.name = name;
			choice.currentValue = QString::number(weight, 'g', 7);
			rewards.push_back(choice);
		}

		for (const RocketForge::StageCustomSetting& setting : RocketForge::CustomSettingsOf(stage->learnerConfig)) {
			if (customSpecs.insert(setting.spec).second)
				customSettings.push_back(HyperparameterChoice(*setting.spec, QString::fromStdString(setting.value)));
		}
	}

	std::sort(rewards.begin(), rewards.end(), [](const OverrideChoice& a, const OverrideChoice& b) { return a.name < b.name; });

	std::vector<OverrideChoice> choices = std::move(rewards);
	for (const RocketForge::HyperparameterOverrideSpec& spec : RocketForge::TrainingStage::HyperparameterOverrides()) {
		OverrideChoice choice = HyperparameterChoice(spec);

		for (const RocketForge::TrainingSetupParameter& parameter : firstStageParameters) {
			if (parameter.group == spec.group && parameter.name == spec.name)
				choice.currentValue = QString::fromStdString(parameter.value);
		}

		if (choice.currentValue.isEmpty() && firstAgentSetup.has_value() && spec.group == "Environment") {
			if (spec.name == "Game Mode")
				choice.currentValue = QString::fromStdString(RocketForge::FormatGameModeName(firstAgentSetup->gameMode));
			else if (spec.name == "Max Team Size")
				choice.currentValue = QString::number(firstAgentSetup->maxTeamSize);
			else if (spec.name == "Obs Builder")
				choice.currentValue = QString::fromStdString(firstAgentSetup->obsBuilderName);
			else if (spec.name == "Action Parser")
				choice.currentValue = QString::fromStdString(firstAgentSetup->actionParserName);
			else if (spec.name == "Use Ball Prediction")
				choice.currentValue = firstAgentSetup->useBallPrediction ? "true" : "false";
		}

		choices.push_back(choice);
	}

	choices.insert(choices.end(), customSettings.begin(), customSettings.end());
	return choices;
}

ParamTestOverrideEditor::ParamTestOverrideEditor(
	std::vector<OverrideChoice> choices,
	std::vector<StageParameterOverride> overrides,
	QWidget* parent)
	: QWidget(parent), m_choices(std::move(choices)), m_overrides(std::move(overrides))
{
	// A list of hyperparameters alone, such as the machine settings, has no type to pick.
	const bool onlyHyperparameters =
		!m_choices.empty() && std::all_of(m_choices.begin(), m_choices.end(), [](const OverrideChoice& choice) {
			return choice.kind == StageParameterOverrideKind::Hyperparameter;
		});

	auto* layout = new QVBoxLayout(this);
	layout->setContentsMargins(0, 0, 0, 0);

	m_kindCombo = new QComboBox(this);
	m_kindCombo->addItem("Reward Weight", static_cast<int>(StageParameterOverrideKind::RewardWeight));
	m_kindCombo->addItem("Hyperparameter", static_cast<int>(StageParameterOverrideKind::Hyperparameter));

	m_parameterCombo = new QComboBox(this);
	m_valueEdit = new QLineEdit(this);
	m_valueEdit->setFixedWidth(OverrideValueEditWidth);
	m_valueChoiceCombo = new QComboBox(this);
	m_valueChoiceCombo->setFixedWidth(OverrideValueEditWidth);
	m_addButton = new QPushButton("Add / Update", this);
	m_removeButton = new QPushButton("Remove Selected", this);

	auto* editLayout = new QGridLayout();

	if (onlyHyperparameters) {
		const int parameterComboColumns = 3;
		m_kindCombo->setCurrentIndex(m_kindCombo->findData(static_cast<int>(StageParameterOverrideKind::Hyperparameter)));
		m_kindCombo->hide();
		editLayout->addWidget(new QLabel("Parameter:", this), 0, 0);
		editLayout->addWidget(m_parameterCombo, 0, 1, 1, parameterComboColumns);
	} else {
		editLayout->addWidget(new QLabel("Type:", this), 0, 0);
		editLayout->addWidget(m_kindCombo, 0, 1);
		editLayout->addWidget(new QLabel("Parameter:", this), 0, 2);
		editLayout->addWidget(m_parameterCombo, 0, 3);
	}

	editLayout->addWidget(new QLabel("Override Value:", this), 1, 0);
	editLayout->addWidget(m_valueEdit, 1, 1);
	editLayout->addWidget(m_valueChoiceCombo, 1, 1);
	editLayout->addWidget(m_addButton, 1, 2);
	editLayout->addWidget(m_removeButton, 1, 3);
	editLayout->setColumnStretch(3, 1);
	layout->addLayout(editLayout);

	m_table = new QTableWidget(this);
	m_table->setColumnCount(3);
	m_table->setHorizontalHeaderLabels({ "Type", "Parameter", "Override Value" });
	m_table->horizontalHeader()->setStretchLastSection(true);
	m_table->verticalHeader()->setVisible(false);
	m_table->setSelectionBehavior(QAbstractItemView::SelectRows);
	m_table->setSelectionMode(QAbstractItemView::SingleSelection);
	m_table->setMaximumHeight(160);
	layout->addWidget(m_table);

	m_table->setColumnHidden(0, onlyHyperparameters);

	connect(m_kindCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, &ParamTestOverrideEditor::RefreshParameterCombo);
	connect(m_parameterCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this]() {
		const OverrideChoice* choice = SelectedChoice();
		RefreshValueEditor(choice ? choice->currentValue : QString());
	});
	connect(m_table, &QTableWidget::itemSelectionChanged, this, &ParamTestOverrideEditor::OnTableSelectionChanged);
	connect(m_addButton, &QPushButton::clicked, this, &ParamTestOverrideEditor::OnAddClicked);
	connect(m_removeButton, &QPushButton::clicked, this, &ParamTestOverrideEditor::OnRemoveClicked);

	RefreshParameterCombo();
	RefreshTable();
}

const std::vector<StageParameterOverride>& ParamTestOverrideEditor::Overrides() const
{
	return m_overrides;
}

const OverrideChoice* ParamTestOverrideEditor::SelectedChoice() const
{
	const QVariant data = m_parameterCombo->currentData();
	if (!data.isValid())
		return nullptr;

	const int choiceIndex = data.toInt();
	return choiceIndex >= 0 && choiceIndex < static_cast<int>(m_choices.size()) ? &m_choices[choiceIndex] : nullptr;
}

QString ParamTestOverrideEditor::EnteredValue() const
{
	const OverrideChoice* choice = SelectedChoice();
	const bool usesChoices = choice && !choice->allowedValues.isEmpty();
	return usesChoices ? m_valueChoiceCombo->currentText() : m_valueEdit->text().trimmed();
}

bool ParamTestOverrideEditor::SelectChoice(const QString& group, const QString& name)
{
	for (int i = 0; i < m_parameterCombo->count(); i++) {
		const OverrideChoice& choice = m_choices[m_parameterCombo->itemData(i).toInt()];
		if (choice.group == group && choice.name == name) {
			m_parameterCombo->setCurrentIndex(i);
			return true;
		}
	}

	return false;
}

void ParamTestOverrideEditor::RefreshParameterCombo()
{
	const StageParameterOverrideKind kind = static_cast<StageParameterOverrideKind>(m_kindCombo->currentData().toInt());

	{
		QSignalBlocker blocker(m_parameterCombo);
		m_parameterCombo->clear();

		for (int i = 0; i < static_cast<int>(m_choices.size()); i++) {
			if (m_choices[i].kind == kind)
				m_parameterCombo->addItem(m_choices[i].DisplayName(), i);
		}
	}

	const OverrideChoice* choice = SelectedChoice();
	m_parameterCombo->setEnabled(choice != nullptr);
	m_addButton->setEnabled(choice != nullptr);
	RefreshValueEditor(choice ? choice->currentValue : QString());
}

void ParamTestOverrideEditor::RefreshValueEditor(const QString& value)
{
	const OverrideChoice* choice = SelectedChoice();
	const bool usesChoices = choice && !choice->allowedValues.isEmpty();

	m_valueEdit->setVisible(!usesChoices);
	m_valueEdit->setEnabled(choice != nullptr);
	m_valueChoiceCombo->setVisible(usesChoices);

	if (!usesChoices) {
		m_valueEdit->setText(value);
		return;
	}

	m_valueChoiceCombo->clear();
	m_valueChoiceCombo->addItems(choice->allowedValues);

	for (int i = 0; i < m_valueChoiceCombo->count(); i++) {
		if (m_valueChoiceCombo->itemText(i).compare(value, Qt::CaseInsensitive) == 0)
			m_valueChoiceCombo->setCurrentIndex(i);
	}
}

void ParamTestOverrideEditor::RefreshTable()
{
	m_table->setRowCount(static_cast<int>(m_overrides.size()));

	for (int row = 0; row < static_cast<int>(m_overrides.size()); row++) {
		const StageParameterOverride& override = m_overrides[row];
		m_table->setItem(row, 0, ReadOnlyItem(OverrideKindLabel(override.kind)));
		m_table->setItem(row, 1, ReadOnlyItem(OverrideDisplayName(override)));
		m_table->setItem(row, 2, ReadOnlyItem(QString::fromStdString(override.value)));
	}

	m_removeButton->setEnabled(m_table->currentRow() >= 0);
	m_table->resizeColumnsToContents();
}

void ParamTestOverrideEditor::OnTableSelectionChanged()
{
	const int row = m_table->currentRow();
	m_removeButton->setEnabled(row >= 0);
	if (row < 0 || row >= static_cast<int>(m_overrides.size()))
		return;

	const StageParameterOverride& override = m_overrides[row];
	m_kindCombo->setCurrentIndex(m_kindCombo->findData(static_cast<int>(override.kind)));

	if (SelectChoice(QString::fromStdString(override.group), QString::fromStdString(override.name)))
		RefreshValueEditor(QString::fromStdString(override.value));
}

void ParamTestOverrideEditor::OnAddClicked()
{
	const OverrideChoice* choice = SelectedChoice();
	if (!choice)
		return;

	const QString value = EnteredValue();
	if (value.isEmpty()) {
		QMessageBox::warning(this, "Parameter Overrides", "Enter a new value.");
		return;
	}

	StageParameterOverride override = {};
	override.kind = choice->kind;
	override.group = choice->group.toStdString();
	override.name = choice->name.toStdString();
	override.value = value.toStdString();

	auto existing = std::find_if(m_overrides.begin(), m_overrides.end(), [&](const StageParameterOverride& current) {
		return SameTarget(current, override);
	});

	if (existing != m_overrides.end())
		*existing = std::move(override);
	else
		m_overrides.push_back(std::move(override));

	RefreshTable();
	emit OverridesChanged();
}

void ParamTestOverrideEditor::OnRemoveClicked()
{
	const int row = m_table->currentRow();
	if (row < 0 || row >= static_cast<int>(m_overrides.size()))
		return;

	m_overrides.erase(m_overrides.begin() + row);
	RefreshTable();
	emit OverridesChanged();
}
