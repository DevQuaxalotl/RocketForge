#pragma once

#include <TrainingSetup/TrainingParameterOverride.h>

#include <QString>
#include <QStringList>
#include <QWidget>

#include <vector>

class QComboBox;
class QLineEdit;
class QPushButton;
class QTableWidget;

/** One override target the editor offers: a reward of a stage's table, a hyperparameter, or a setting of a bot's add-on or optimizer. */
struct OverrideChoice {
	RocketForgeTraining::StageParameterOverrideKind kind = RocketForgeTraining::StageParameterOverrideKind::Hyperparameter;
	QString group;
	QString name;

	/** The stage's own value, when its setup snapshot has one. */
	QString currentValue;

	/** Choice entries only: every accepted value. */
	QStringList allowedValues;

	QString DisplayName() const;
};

/**
 * Reward choices from each named stage's reward table (each name once), then every hyperparameter override in table order,
 * then the settings of the stages' training add-ons and custom optimizers (each once), which a stage without either has none of.
 * Hyperparameters show the first stage's value when its setup snapshot has one; a stage that cannot be built adds no rewards.
 */
std::vector<OverrideChoice> BuildOverrideChoices(const QString& agentName, const QStringList& stageNames);

/** Edits one override list: pick a target, enter a value (a combo box for a Choice entry), add, update or remove. */
class ParamTestOverrideEditor : public QWidget
{
	Q_OBJECT
public:
	ParamTestOverrideEditor(
		std::vector<OverrideChoice> choices,
		std::vector<RocketForgeTraining::StageParameterOverride> overrides,
		QWidget* parent = nullptr);

	const std::vector<RocketForgeTraining::StageParameterOverride>& Overrides() const;

signals:
	void OverridesChanged();

private:
	friend class TrainingDashboardTests;

	const OverrideChoice* SelectedChoice() const;
	QString EnteredValue() const;

	/** Selects the parameter combo entry for group/name; false when the current kind lists no such entry. */
	bool SelectChoice(const QString& group, const QString& name);
	void RefreshParameterCombo();
	void RefreshValueEditor(const QString& value);
	void RefreshTable();
	void OnTableSelectionChanged();
	void OnAddClicked();
	void OnRemoveClicked();

	std::vector<OverrideChoice> m_choices;
	std::vector<RocketForgeTraining::StageParameterOverride> m_overrides;

	QComboBox* m_kindCombo = nullptr;
	QComboBox* m_parameterCombo = nullptr;
	QLineEdit* m_valueEdit = nullptr;
	QComboBox* m_valueChoiceCombo = nullptr;
	QPushButton* m_addButton = nullptr;
	QPushButton* m_removeButton = nullptr;
	QTableWidget* m_table = nullptr;
};
