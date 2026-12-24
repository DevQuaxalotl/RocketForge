#include "MachineSettingsDialog.h"

#include "ParamTesting/ParamTestOverrideEditor.h"
#include "ThemeUtils.h"

#include <Settings/MachineSettings.h>
#include <TrainingSetup/HyperparameterOverrides.h>

#include <QDialogButtonBox>
#include <QLabel>
#include <QMessageBox>
#include <QVBoxLayout>

#include <algorithm>

using namespace RocketForgeTraining;

namespace {
	constexpr int DialogWidth = 760;

	// Tall enough to show a few rows of the override table; the editor caps the table itself.
	constexpr int DialogHeight = 340;

	/** The override editor's choices narrowed to execution settings, with the process's own added. */
	std::vector<OverrideChoice> ExecutionSettingChoices(const QString& agentName, const QStringList& stageNames) {
		std::vector<OverrideChoice> choices = BuildOverrideChoices(agentName, stageNames);
		std::erase_if(choices, [](const OverrideChoice& choice) {
			return choice.kind != StageParameterOverrideKind::Hyperparameter ||
				!RocketForge::IsExecutionSetting(choice.group.toStdString(), choice.name.toStdString());
		});

		for (const RocketForge::HyperparameterOverrideSpec& spec : RocketForge::ProcessExecutionSettings()) {
			OverrideChoice choice;
			choice.group = QString::fromStdString(spec.group);
			choice.name = QString::fromStdString(spec.name);

			// No stage supplies a value for these, so the current one is what a run uses when nothing sets it: off, or 0 for a number.
			if (spec.valueKind == RocketForge::OverrideValueKind::Bool) {
				choice.allowedValues = {"true", "false"};
				choice.currentValue = "false";
			} else {
				choice.currentValue = "0";
			}

			choices.push_back(choice);
		}

		return choices;
	}
}

MachineSettingsDialog::MachineSettingsDialog(
	const QString& agentName,
	const QStringList& stageNames,
	const std::filesystem::path& settingsPath,
	QWidget* parent
) :
		QDialog(parent),
		m_settingsPath(settingsPath) {
	const MachineSettingsLoadResult loaded = LoadMachineSettings(settingsPath);
	std::vector<StageParameterOverride> overrides;

	if (loaded.ok) {
		overrides = loaded.value.executionOverrides;
	} else {
		QStringList errors;
		for (const std::string& error : loaded.errors)
			errors << QString::fromStdString(error);
		m_loadErrors = errors.join("\n");
	}

	auto* introLabel = new QLabel(
		"Execution settings fit training to this machine's speed and memory. "
		"They apply to every GUI and console run on this machine, over each stage's own values, "
		"and a run with different values still continues the same segment. "
		"They are saved in forge_machine_settings.json at the repository root. "
		"Changes to Performance Cores Only, Collection Threads and Idle Spin Microseconds take effect after an app restart.",
		this
	);
	m_editor = new ParamTestOverrideEditor(ExecutionSettingChoices(agentName, stageNames), overrides, this);
	auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);

	setWindowTitle("Machine Settings");
	resize(DialogWidth, DialogHeight);
	introLabel->setWordWrap(true);
	introLabel->setProperty(ForgeGUI::TextRoleProperty, "muted");

	auto* layout = new QVBoxLayout(this);
	layout->addWidget(introLabel);
	layout->addWidget(m_editor);
	layout->addWidget(buttons);

	connect(buttons, &QDialogButtonBox::accepted, this, &MachineSettingsDialog::accept);
	connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

QString MachineSettingsDialog::LoadErrors() const {
	return m_loadErrors;
}

void MachineSettingsDialog::accept() {
	MachineSettings settings;
	settings.executionOverrides = m_editor->Overrides();

	std::string error;

	if (!SaveMachineSettings(m_settingsPath, settings, &error)) {
		QMessageBox::warning(this, "Cannot save machine settings", QString::fromStdString(error));
		return;
	}

	QDialog::accept();
}
