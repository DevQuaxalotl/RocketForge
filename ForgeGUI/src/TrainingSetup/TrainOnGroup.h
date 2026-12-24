#pragma once

#include <TrainingStageTypes.h>
#include <TrainingSetup/TrainingParameterOverride.h>

#include <QGroupBox>
#include <QString>

#include <vector>

class ParamTestOverrideEditor;
class QComboBox;
class QLabel;
class QLineEdit;
class QShowEvent;
class QToolButton;
class QVBoxLayout;
class QWidget;

/**
 * Edits one queue row's parameterOverrides: a picker each for the team sizes and the game mode,
 * and a collapsible editor for every other override.
 * A picker left on "Stage default" stores nothing.
 */
class TrainOnGroup : public QGroupBox {
	Q_OBJECT
public:
	/** Starts with no overrides and no stage; call SetStage() to fill in the stage's defaults. */
	explicit TrainOnGroup(QWidget* parent = nullptr);

	/** Names the stage whose defaults and overridable settings the group shows. They load once the group is visible. */
	void SetStage(const QString& agentName, const QString& stageName);

	/** Shows a saved row's overrides without emitting OverridesChanged. */
	void SetOverrides(const std::vector<RocketForgeTraining::StageParameterOverride>& overrides);

	/** Every override of the row, the pickers' included, as the queue entry saves them. */
	const std::vector<RocketForgeTraining::StageParameterOverride>& Overrides() const;

	/** Locks every value; the other overrides can still be opened and read. */
	void SetReadOnly(bool readOnly);

	/** What the row trains differently from its stage, such as "Hoops · 2 overrides"; empty when nothing is overridden. */
	QString Summary() const;

signals:
	/** The user changed an override. */
	void OverridesChanged();

protected:
	void showEvent(QShowEvent* event) override;

private:
	friend class TrainingDashboardTests;

	/** What the stage trains on without this row's overrides. */
	struct StageDefaults {
		QString gameMode;
		std::vector<RocketForge::WeightedTeamSize> teamSizes;
		int maxTeamSize = 0;
	};

	QString OverrideValue(const char* name) const;
	void SetOverrideValue(const char* name, const QString& value);
	std::vector<RocketForgeTraining::StageParameterOverride> OtherOverrides() const;

	/** The largest team the row can train, 0 when unknown. The row's own Max Team Size override replaces the agent's. */
	int MaxTeamSize() const;

	/** Why text is not a mix this row can train, or an empty string. */
	QString TeamSizesError(const QString& text) const;

	void LoadStageDefaults();
	void RefreshIfVisible();
	void RefreshPickers();
	void RefreshCustomEdit(bool custom, const QString& text);
	void RefreshOtherOverridesButton();
	void RebuildEditor();
	void OnTeamSizesPicked();
	void OnCustomTeamSizesEdited();
	void OnOtherOverridesChanged();

	QString m_agentName;
	QString m_stageName;
	StageDefaults m_defaults;
	bool m_defaultsStale = true;
	bool m_readOnly = false;
	std::vector<RocketForgeTraining::StageParameterOverride> m_overrides;

	QComboBox* m_teamSizesCombo = nullptr;
	QLineEdit* m_customTeamSizesEdit = nullptr;
	QLabel* m_teamSizesErrorLabel = nullptr;
	QComboBox* m_gameModeCombo = nullptr;
	QToolButton* m_otherOverridesButton = nullptr;
	QWidget* m_otherOverridesPanel = nullptr;
	QVBoxLayout* m_otherOverridesLayout = nullptr;
	ParamTestOverrideEditor* m_editor = nullptr;
};
