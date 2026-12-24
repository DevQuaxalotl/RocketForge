#pragma once

#include <QDialog>
#include <QString>
#include <QStringList>

#include <filesystem>

class ParamTestOverrideEditor;

/**
 * Edits this machine's execution settings in forge_machine_settings.json.
 * They fit training to the machine's speed and memory, apply to every GUI and console run on this machine,
 * and never change which segment a run continues.
 */
class MachineSettingsDialog : public QDialog {
	Q_OBJECT

public:
	/**
	 * Loads settingsPath; an invalid file opens with an empty list and its errors in LoadErrors(), and stays untouched until OK.
	 * agentName and stageNames supply each setting's current value, as in the param-test override editor.
	 */
	MachineSettingsDialog(
		const QString& agentName,
		const QStringList& stageNames,
		const std::filesystem::path& settingsPath,
		QWidget* parent = nullptr
	);

	/** Why the file couldn't be loaded, one problem per line; empty when it loaded or was missing. */
	QString LoadErrors() const;

	/** Saves the list and closes; when the save fails, shows why and stays open. */
	void accept() override;

private:
	friend class TrainingDashboardTests;

	std::filesystem::path m_settingsPath;
	QString m_loadErrors;
	ParamTestOverrideEditor* m_editor = nullptr;
};
