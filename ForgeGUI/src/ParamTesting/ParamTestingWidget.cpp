#include "ParamTestingWidget.h"

#include "../FormatUtils.h"
#include "../MainWindow/TrainingStartPreflight.h"
#include "../ThemeUtils.h"
#include "../TimestepSpinBox.h"
#include "../Widgets/AgentComboBox.h"

#include <ParamTesting/ParamTestBenchmarkSetup.h>
#include <ParamTesting/ParamTestExpansion.h>
#include <Settings/ForgePresets.h>
#include <StageQueue/StageQueueRunner.h>
#include <StageRegistry.h>
#include <Storage/SettingsFileLock.h>
#include <Storage/TrainingBuildLock.h>

#include <RocketForgeInference/Agents/AgentRegistry.h>

#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QIcon>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPainter>
#include <QPen>
#include <QPushButton>
#include <QRadioButton>
#include <QResizeEvent>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSize>
#include <QSpinBox>
#include <QSplitter>
#include <QStyle>
#include <QTimer>
#include <QToolButton>
#include <QVariant>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <utility>

using namespace RocketForgeTraining;

namespace
{
	constexpr const char* AllStagesLabel = "All Stages";
	constexpr int RowActionButtonSize = 24;
	constexpr int RowActionButtonSpacing = 6;
	constexpr int SaveDebounceMilliseconds = 500;
	constexpr double TimestepsPerMillion = 1'000'000.0;
	constexpr const char* NeutralBorderColor = "#d8c990";
	constexpr const char* PresetColor = "#73c88f";
	constexpr const char* StartColor = "#b9cf45";
	constexpr const char* ChainColor = "#5aa9c4";
	constexpr const char* ArmsColor = "#e2a84b";
	constexpr const char* ErrorColor = "#e47777";
	constexpr const char* ParamTestingBorderColorProperty = "paramTestingBorderColor";
	constexpr const char* ParamTestingAccentColorProperty = "paramTestingAccentColor";

	const QStringList RowColors = {
		"#e2a84b",
		"#e47777",
		"#d98bbd",
		"#b78bd9",
		"#73c88f",
		"#b9cf45",
		"#62c6cc",
		"#5aa9c4"
	};

	QIcon MakeChevronIcon(bool up)
	{
		constexpr int iconSize = 16;
		QPixmap pixmap(iconSize, iconSize);
		pixmap.fill(Qt::transparent);

		QPainter painter(&pixmap);
		painter.setRenderHint(QPainter::Antialiasing, true);
		QPen pen(QColor("#d8d0bf"), 2.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
		painter.setPen(pen);

		const QPointF left(4.0, up ? 10.0 : 6.0);
		const QPointF center(8.0, up ? 6.0 : 10.0);
		const QPointF right(12.0, up ? 10.0 : 6.0);
		painter.drawLine(left, center);
		painter.drawLine(center, right);

		return QIcon(pixmap);
	}

	class InlineStepSpinBox : public QSpinBox
	{
	public:
		explicit InlineStepSpinBox(QWidget* parent = nullptr)
			: QSpinBox(parent)
		{
			setButtonSymbols(QAbstractSpinBox::NoButtons);
			lineEdit()->setTextMargins(0, 0, (StepButtonSize * 2) + StepButtonGap + StepButtonTextMargin, 0);

			m_stepUpButton = MakeStepButton(true);
			m_stepDownButton = MakeStepButton(false);
		}

	protected:
		void resizeEvent(QResizeEvent* event) override
		{
			QSpinBox::resizeEvent(event);

			const int y = (height() - StepButtonSize) / 2;
			const int downX = width() - StepButtonRightMargin - StepButtonSize;
			const int upX = downX - StepButtonGap - StepButtonSize;

			m_stepUpButton->setGeometry(upX, y, StepButtonSize, StepButtonSize);
			m_stepDownButton->setGeometry(downX, y, StepButtonSize, StepButtonSize);
		}

	private:
		static constexpr int StepButtonSize = 22;
		static constexpr int StepButtonGap = 2;
		static constexpr int StepButtonRightMargin = 3;
		static constexpr int StepButtonTextMargin = 18;

		QToolButton* MakeStepButton(bool up)
		{
			auto* button = new QToolButton(this);
			button->setObjectName(up ? "targetTimestepsStepUpButton" : "targetTimestepsStepDownButton");
			button->setFixedSize(StepButtonSize, StepButtonSize);
			button->setIcon(MakeChevronIcon(up));
			button->setIconSize(QSize(15, 15));
			button->setAutoRepeat(true);
			button->setFocusPolicy(Qt::NoFocus);
			button->setToolTip(up ? "Increase value" : "Decrease value");
			connect(button, &QToolButton::clicked, this, [this, up]() { stepBy(up ? 1 : -1); });
			return button;
		}

		QToolButton* m_stepUpButton = nullptr;
		QToolButton* m_stepDownButton = nullptr;
	};

	QString ParamTestingGroupStyle(const QString& borderColor, const QString& accentColor)
	{
		return QString(
			"QGroupBox { border: 1px solid %1; border-radius: 4px; margin-top: 8px; }"
			"QGroupBox::title { color: %2; subcontrol-origin: margin; left: 8px; padding: 0 4px; }"
			"QGroupBox QComboBox, QGroupBox QComboBox:disabled, QGroupBox QLineEdit, QGroupBox QLineEdit:disabled, QGroupBox QTextEdit, QGroupBox QTextEdit:disabled, QGroupBox QAbstractSpinBox, QGroupBox QAbstractSpinBox:disabled, QGroupBox QTableWidget { color: %2; font-weight: 600; }"
			"QGroupBox QComboBox QAbstractItemView { selection-color: %2; }"
			"QGroupBox QTableWidget::item:selected { color: %2; }"
			"QGroupBox QCheckBox:checked, QGroupBox QCheckBox:checked:disabled { color: %2; font-weight: 600; }"
			"QGroupBox QCheckBox::indicator:checked, QGroupBox QCheckBox::indicator:checked:disabled { background-color: %2; border-color: %2; image: url(:/icons/check-dark.svg); }"
			"QGroupBox QPushButton:hover, QGroupBox QToolButton:hover, QGroupBox QComboBox:hover, QGroupBox QLineEdit:hover, QGroupBox QAbstractSpinBox:hover { border-color: %2; }"
			"QGroupBox QCheckBox::indicator:hover:!checked { border-color: %2; }")
			.arg(borderColor, accentColor);
	}

	void SetParamTestingGroupStyle(QGroupBox* group, const QString& borderColor, const QString& accentColor)
	{
		group->setProperty(ParamTestingBorderColorProperty, borderColor);
		group->setProperty(ParamTestingAccentColorProperty, accentColor);
		group->setStyleSheet(ForgeGUI::ApplyColorPreference(
			ParamTestingGroupStyle(borderColor, accentColor),
			ForgeGUI::ApplicationColorsEnabled()));
	}

	QToolButton* MakeRowButton(const QString& objectName, const QString& toolTip, QWidget* parent)
	{
		auto* button = new QToolButton(parent);
		button->setObjectName(objectName);
		button->setFixedSize(RowActionButtonSize, RowActionButtonSize);
		button->setToolTip(toolTip);
		return button;
	}

	/** Hides every item's widget and schedules it for deletion: a row's own buttons rebuild the list from their click handlers. */
	void ClearLayout(QVBoxLayout* layout)
	{
		while (QLayoutItem* item = layout->takeAt(0)) {
			if (QWidget* widget = item->widget()) {
				widget->hide();
				widget->deleteLater();
			}

			delete item;
		}
	}

	QString ModsSummary(const std::vector<StageParameterOverride>& overrides)
	{
		return QString("%1 Mod%2").arg(static_cast<int>(overrides.size())).arg(overrides.size() == 1 ? "" : "s");
	}

	uint64_t MillionsToTimesteps(double millions)
	{
		return static_cast<uint64_t>(std::llround(millions * TimestepsPerMillion));
	}

	bool ArmHasProgress(const ParamTestArm& arm)
	{
		return arm.skipped || !LatestArmSegmentId(arm).empty();
	}

	QString ArmStateText(const ParamTestArmStatus& status, size_t chainLength)
	{
		switch (status.state) {
		case ParamTestArmStatus::State::NotStarted:
			return "Not started";
		case ParamTestArmStatus::State::InProgress:
			return QString("Stage %1 of %2").arg(status.nextChainIndex + 1).arg(chainLength);
		case ParamTestArmStatus::State::Finished:
			return "Finished";
		case ParamTestArmStatus::State::Skipped:
			return "Skipped";
		}

		return {};
	}

	/** Recorded ids plain, planned ids in parentheses, slots with neither as a dash. */
	QString ArmSegmentsText(const ParamTestArm& arm, const ParamTestArmStatus& status)
	{
		QStringList parts;
		for (size_t slot = 0; slot < status.segmentIds.size(); ++slot) {
			const QString segmentId = QString::fromStdString(status.segmentIds[slot]);
			const bool recorded = slot < arm.segmentIds.size() && !arm.segmentIds[slot].empty();

			if (segmentId.isEmpty())
				parts << QString::fromUtf8("—");
			else
				parts << (recorded ? segmentId : "(" + segmentId + ")");
		}

		return parts.join(QString::fromUtf8(" → "));
	}
}

ParamTestingWidget::ParamTestingWidget(QWidget* parent)
	: QWidget(parent), m_benchmarkSettingsPath(GetDefaultModelBenchmarkSettingsPath())
{
	auto* root = new QVBoxLayout(this);
	auto* splitter = new QSplitter(Qt::Horizontal, this);
	root->addWidget(splitter, 1);

	auto* leftPane = new QWidget(splitter);
	auto* leftLayout = new QVBoxLayout(leftPane);
	leftLayout->setContentsMargins(0, 0, 6, 0);

	auto* rightScroll = new QScrollArea(splitter);
	rightScroll->setWidgetResizable(true);
	auto* rightPane = new QWidget(rightScroll);
	rightPane->setObjectName("paramTestingRightPane");
	auto* rightLayout = new QVBoxLayout(rightPane);
	rightLayout->setContentsMargins(6, 0, 0, 0);
	rightScroll->setWidget(rightPane);

	splitter->addWidget(leftPane);
	splitter->addWidget(rightScroll);
	splitter->setStretchFactor(0, 1);
	splitter->setStretchFactor(1, 1);
	splitter->setSizes({ 600, 700 });

	// Preset
	auto* presetGroup = new QGroupBox("Param Test", this);
	SetParamTestingGroupStyle(presetGroup, NeutralBorderColor, PresetColor);
	auto* presetLayout = new QGridLayout(presetGroup);

	m_agentCombo = new AgentComboBox(presetGroup);
	m_presetCombo = new QComboBox(presetGroup);
	m_newPresetButton = new QPushButton("New Param Test", presetGroup);
	m_noticeLabel = new QLabel(presetGroup);
	m_noticeLabel->setWordWrap(true);

	presetLayout->addWidget(new QLabel("Agent:", presetGroup), 0, 0);
	presetLayout->addWidget(m_agentCombo, 0, 1);
	presetLayout->addWidget(new QLabel("Preset:", presetGroup), 0, 2);
	presetLayout->addWidget(m_presetCombo, 0, 3);
	presetLayout->addWidget(m_newPresetButton, 0, 4);
	presetLayout->addWidget(m_noticeLabel, 1, 0, 1, 5);
	presetLayout->setColumnStretch(1, 1);
	presetLayout->setColumnStretch(3, 1);
	leftLayout->addWidget(presetGroup);

	// Start
	m_startGroup = new QGroupBox("Start", this);
	SetParamTestingGroupStyle(m_startGroup, NeutralBorderColor, StartColor);
	auto* startLayout = new QGridLayout(m_startGroup);

	m_startFreshRadio = new QRadioButton("Fresh model", m_startGroup);
	m_startSegmentRadio = new QRadioButton("From a saved segment", m_startGroup);
	m_startFreshRadio->setChecked(true);
	m_buildCombo = new QComboBox(m_startGroup);
	m_buildCombo->setToolTip("The build every arm trains in; a start segment must be in it.");
	m_startStageCombo = new QComboBox(m_startGroup);
	m_startSegmentCombo = new QComboBox(m_startGroup);

	auto* modeLayout = new QHBoxLayout();
	modeLayout->addWidget(m_startFreshRadio);
	modeLayout->addWidget(m_startSegmentRadio);
	modeLayout->addStretch();

	startLayout->addLayout(modeLayout, 0, 0, 1, 4);
	startLayout->addWidget(new QLabel("Build:", m_startGroup), 1, 0);
	startLayout->addWidget(m_buildCombo, 1, 1);
	startLayout->addWidget(new QLabel("Stage Filter:", m_startGroup), 1, 2);
	startLayout->addWidget(m_startStageCombo, 1, 3);
	startLayout->addWidget(new QLabel("Start Segment:", m_startGroup), 2, 0);
	startLayout->addWidget(m_startSegmentCombo, 2, 1, 1, 3);
	startLayout->setColumnStretch(1, 1);
	startLayout->setColumnStretch(3, 1);
	leftLayout->addWidget(m_startGroup);

	// Benchmarking
	auto* benchmarkGroup = new QGroupBox("Benchmarking", this);
	SetParamTestingGroupStyle(benchmarkGroup, NeutralBorderColor, StartColor);
	auto* benchmarkLayout = new QHBoxLayout(benchmarkGroup);

	m_runBenchmarkCheck = new QCheckBox("Run Model Benchmark After the Test", benchmarkGroup);
	m_runBenchmarkCheck->setChecked(true);
	m_benchmarkGamesSpin = new InlineStepSpinBox(benchmarkGroup);
	m_benchmarkGamesSpin->setRange(1, 100'000);
	m_benchmarkGamesSpin->setValue(1000);
	m_benchmarkGamesSpin->setMinimumWidth(140);
	m_setupBenchmarkButton = new QPushButton("Set Up Benchmark", benchmarkGroup);

	benchmarkLayout->addWidget(m_runBenchmarkCheck);
	benchmarkLayout->addSpacing(12);
	benchmarkLayout->addWidget(new QLabel("Games per Team Size:", benchmarkGroup));
	benchmarkLayout->addWidget(m_benchmarkGamesSpin);
	benchmarkLayout->addStretch();
	benchmarkLayout->addWidget(m_setupBenchmarkButton);
	leftLayout->addWidget(benchmarkGroup);

	// Validation and actions
	m_validationLabel = new QLabel(this);
	m_validationLabel->setWordWrap(true);
	m_validationLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
	m_validationLabel->setStyleSheet(QString("color: %1;").arg(ErrorColor));

	m_runButton = new QPushButton("Run Param Test", this);
	m_resetAllButton = new QPushButton("Reset Progress", this);
	m_resetAllButton->setToolTip("Clear every arm's recorded segments. Segments on disk are kept.");
	m_statusLabel = new QLabel(this);
	m_statusLabel->setWordWrap(true);

	auto* runLayout = new QHBoxLayout();
	runLayout->addWidget(m_runButton);
	runLayout->addWidget(m_resetAllButton);
	runLayout->addStretch();

	leftLayout->addWidget(m_validationLabel);
	leftLayout->addLayout(runLayout);
	leftLayout->addWidget(m_statusLabel);
	leftLayout->addStretch(1);

	// Chain
	m_chainGroup = new QGroupBox("Chain", this);
	SetParamTestingGroupStyle(m_chainGroup, NeutralBorderColor, ChainColor);
	auto* chainLayout = new QVBoxLayout(m_chainGroup);

	m_addChainButton = new QPushButton("Add Stage", m_chainGroup);
	m_targetStepSpin = new TimestepSpinBox(m_chainGroup);
	m_targetStepSpin->setDecimals(3);
	m_targetStepSpin->setRange(0.001, 1'000'000.0);
	m_targetStepSpin->setValue(250.0);
	m_targetStepSpin->setMinimumWidth(160);
	m_fillTargetsButton = new QPushButton("Fill Targets", m_chainGroup);
	m_fillTargetsButton->setToolTip("Set each stage's target to the start segment's timesteps (or 0) plus this many timesteps per stage.");

	auto* chainButtons = new QHBoxLayout();
	chainButtons->addWidget(m_addChainButton);
	chainButtons->addStretch();
	chainButtons->addWidget(new QLabel("Plus per stage:", m_chainGroup));
	chainButtons->addWidget(m_targetStepSpin);
	chainButtons->addWidget(m_fillTargetsButton);
	chainLayout->addLayout(chainButtons);

	m_chainListLayout = new QVBoxLayout();
	m_chainListLayout->setSpacing(8);
	chainLayout->addLayout(m_chainListLayout);
	rightLayout->addWidget(m_chainGroup);

	// Arms
	m_armsGroup = new QGroupBox("Arms", this);
	SetParamTestingGroupStyle(m_armsGroup, NeutralBorderColor, ArmsColor);
	auto* armsLayout = new QVBoxLayout(m_armsGroup);

	m_addArmButton = new QPushButton("Add Arm", m_armsGroup);

	auto* armButtons = new QHBoxLayout();
	armButtons->addWidget(m_addArmButton);
	armButtons->addStretch();
	armsLayout->addLayout(armButtons);

	m_armListLayout = new QVBoxLayout();
	m_armListLayout->setSpacing(8);
	armsLayout->addLayout(m_armListLayout);
	rightLayout->addWidget(m_armsGroup);
	rightLayout->addStretch(1);

	m_saveDebounceTimer = new QTimer(this);
	m_saveDebounceTimer->setSingleShot(true);
	m_saveDebounceTimer->setInterval(SaveDebounceMilliseconds);

	connect(m_agentCombo, &AgentComboBox::AgentChanged, this, &ParamTestingWidget::OnAgentChanged);
	connect(m_presetCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, &ParamTestingWidget::OnPresetComboChanged);
	connect(m_newPresetButton, &QPushButton::clicked, this, &ParamTestingWidget::OnNewPresetClicked);
	connect(m_startSegmentRadio, &QRadioButton::toggled, this, &ParamTestingWidget::OnStartModeToggled);
	connect(m_buildCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, &ParamTestingWidget::OnBuildChanged);
	connect(m_startStageCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this]() {
		RefreshStartSegmentCombo();
		OnStartSegmentChanged();
	});
	connect(m_startSegmentCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, &ParamTestingWidget::OnStartSegmentChanged);
	connect(m_addChainButton, &QPushButton::clicked, this, &ParamTestingWidget::AddChainStage);
	connect(m_fillTargetsButton, &QPushButton::clicked, this, &ParamTestingWidget::FillChainTargets);
	connect(m_addArmButton, &QPushButton::clicked, this, &ParamTestingWidget::AddArm);
	connect(m_runButton, &QPushButton::clicked, this, &ParamTestingWidget::OnRunClicked);
	connect(m_resetAllButton, &QPushButton::clicked, this, &ParamTestingWidget::OnResetAllClicked);
	connect(m_setupBenchmarkButton, &QPushButton::clicked, this, &ParamTestingWidget::OnSetUpBenchmarkClicked);
	connect(m_runBenchmarkCheck, &QCheckBox::toggled, m_benchmarkGamesSpin, &QWidget::setEnabled);
	connect(m_saveDebounceTimer, &QTimer::timeout, this, [this]() { SaveEdits(nullptr); });

	connect(&ModelCatalog::Instance(), &ModelCatalog::Changed, this, [this](const QString& agent) {
		if (agent != m_agentName)
			return;

		RefreshStartPickers();
		Revalidate();
		RefreshArmStatus();
		UpdateInputState();
	});
	connect(&ModelCatalog::Instance(), &ModelCatalog::Failed, this, [this](const QString& agent, const QString& error) {
		if (agent == m_agentName)
			m_startSegmentCombo->setToolTip("Model refresh failed: " + error);
	});

	OnAgentChanged(m_agentCombo->CurrentAgentName());
}

ParamTestingWidget::~ParamTestingWidget()
{
	// A parent being torn down may already have destroyed what PresetSaved's receivers touch.
	const QSignalBlocker blocker(this);
	FlushPendingSave();
}

/**************** Preset selection ****************/

void ParamTestingWidget::SetPreset(const QString& agentName, const QString& presetName)
{
	QString error;
	if (!FlushPendingSave(&error))
		SetStatus("The previous preset was not saved: " + error, true);

	if (agentName != m_agentName) {
		m_agentName = agentName;
		m_overrideChoices.clear();

		m_agentCombo->Populate();
		m_agentCombo->SetCurrentAgent(agentName);
	}

	RefreshPresetCombo();
	LoadPreset(agentName, presetName);
}

void ParamTestingWidget::FollowTrainingAgent(const QString& agentName)
{
	m_agentCombo->FollowAgent(agentName);
}

void ParamTestingWidget::OnAgentChanged(const QString& agentName)
{
	QString error;
	if (!FlushPendingSave(&error))
		SetStatus("The previous preset was not saved: " + error, true);

	m_agentName = agentName;
	m_overrideChoices.clear();
	RefreshPresetCombo();

	const QString remembered = m_presetByAgent.value(agentName);
	const int rememberedIndex = m_presetCombo->findData(remembered);
	const int index = rememberedIndex >= 0 ? rememberedIndex : (m_presetCombo->count() > 0 ? 0 : -1);
	const QString presetName = index >= 0 ? m_presetCombo->itemData(index).toString() : QString();

	LoadPreset(agentName, presetName);
}

void ParamTestingWidget::OnPresetComboChanged(int index)
{
	if (index < 0)
		return;

	SetPreset(m_agentName, m_presetCombo->itemData(index).toString());
}

void ParamTestingWidget::OnNewPresetClicked()
{
	bool accepted = false;
	const QString presetName = QInputDialog::getText(
		this, "New Param Test", "Preset name:", QLineEdit::Normal, QString(), &accepted).trimmed();

	if (!accepted || presetName.isEmpty())
		return;

	QString error;
	if (!CreateParamTestPreset(presetName, &error))
		QMessageBox::warning(this, "New Param Test", error);
}

bool ParamTestingWidget::CreateParamTestPreset(const QString& presetName, QString* error)
{
	if (m_agentName.isEmpty()) {
		*error = "Select an agent first.";
		return false;
	}

	ParamTestSettings paramTest;
	paramTest.arms.resize(1);
	paramTest.arms[0].name = "baseline";

	ForgeSettings content;
	content.agentName = m_agentName.toStdString();
	content.paramTest = paramTest;

	std::string createError;
	if (!CreatePreset(content.agentName, presetName.toStdString(), content, &createError)) {
		*error = QString::fromStdString(createError);
		return false;
	}

	emit PresetsChanged(m_agentName);
	SetPreset(m_agentName, presetName);
	return true;
}

void ParamTestingWidget::RefreshPresets(const QString& agentName)
{
	if (agentName != m_agentName)
		return;

	RefreshPresetCombo();

	if (m_presetName.isEmpty() || std::filesystem::exists(GetPresetSettingsPath(agentName.toStdString(), m_presetName.toStdString())))
		return;

	// The edit belongs to a preset that no longer exists, so it is discarded rather than left to fail on save.
	m_saveDebounceTimer->stop();
	m_presetByAgent.remove(agentName);

	const QString nextPreset = m_presetCombo->count() > 0 ? m_presetCombo->itemData(0).toString() : QString();
	LoadPreset(agentName, nextPreset);
}

void ParamTestingWidget::PresetRenamed(const QString& agentName, const QString& oldName, const QString& newName)
{
	if (m_presetByAgent.value(agentName) == oldName)
		m_presetByAgent[agentName] = newName;

	if (agentName != m_agentName || m_presetName != oldName) {
		RefreshPresets(agentName);
		return;
	}

	// The caller saved any pending edit before renaming, so reloading under the new name loses nothing.
	RefreshPresetCombo();
	LoadPreset(agentName, newName);
}

void ParamTestingWidget::ReloadShownPreset()
{
	if (m_presetName.isEmpty())
		return;

	// The save adopts the arm progress recorded in the file, so the pending edit keeps the pulled progress too.
	QString error;
	if (!FlushPendingSave(&error)) {
		SetStatus(QString("Pulled progress not shown: the pending edit could not be saved (%1).").arg(error), true);
		return;
	}

	RefreshPresetCombo();
	LoadPreset(m_agentName, m_presetName);
}

void ParamTestingWidget::RefreshPresetCombo()
{
	QSignalBlocker blocker(m_presetCombo);
	m_presetCombo->clear();

	if (m_agentName.isEmpty())
		return;

	std::vector<std::string> presetNames;
	try {
		presetNames = ListPresetNames(m_agentName.toStdString());
	} catch (const std::exception&) {
		return;
	}

	for (const std::string& presetName : presetNames) {
		const ForgeSettingsLoadResult loaded = LoadForgeSettings(GetPresetSettingsPath(m_agentName.toStdString(), presetName));
		if (loaded.ok && loaded.value.paramTest.has_value())
			m_presetCombo->addItem(QString::fromStdString(presetName), QString::fromStdString(presetName));
	}

	m_presetCombo->setCurrentIndex(m_presetCombo->findData(m_presetName));
}

void ParamTestingWidget::LoadPreset(const QString& agentName, const QString& presetName)
{
	m_saveDebounceTimer->stop();
	m_agentName = agentName;
	m_presetName = presetName;
	m_settings.reset();
	m_loadError.clear();
	SetStatus({});

	if (!presetName.isEmpty()) {
		try {
			ForgeSettingsLoadResult loaded = LoadForgeSettings(GetPresetSettingsPath(agentName.toStdString(), presetName.toStdString()));
			if (loaded.ok) {
				m_settings = std::move(loaded.value);
				m_settings->agentName = agentName.toStdString();
			} else {
				QStringList errors;
				for (const RocketForge::JsonError& loadError : loaded.errors)
					errors << QString::fromStdString(loadError.ToString());

				m_loadError = errors.join("\n");
			}
		} catch (const std::exception& loadError) {
			m_loadError = QString::fromUtf8(loadError.what());
		}
	}

	if (IsParamTestLoaded()) {
		m_presetByAgent[agentName] = presetName;
		m_chainExpanded.assign(EditedParamTest().chain.size(), false);
		m_armExpanded.assign(EditedParamTest().arms.size(), false);
	}

	{
		QSignalBlocker blocker(m_presetCombo);
		m_presetCombo->setCurrentIndex(m_presetCombo->findData(presetName));
	}

	RefreshStartPickers();
	RebuildRows();
	Revalidate();
	RefreshArmStatus();
	UpdateInputState();
}

/**************** Start pickers ****************/

void ParamTestingWidget::RefreshStartPickers()
{
	m_catalog = m_agentName.isEmpty() ? std::make_shared<const ModelCatalogSnapshot>() : ModelCatalog::Instance().Get(m_agentName);
	m_startSegmentCombo->setToolTip(m_catalog->ProblemText());

	{
		QSignalBlocker blocker(m_buildCombo);
		const QString previous = m_buildCombo->currentText();
		m_buildCombo->clear();

		for (const BuildSummary& build : m_catalog->storage.builds) {
			const std::string buildName = build.buildName.empty() ? build.folderName : build.buildName;
			if (!buildName.empty())
				m_buildCombo->addItem(QString::fromStdString(buildName));
		}

		// The preset's build is listed even before it exists, since the first arm creates it.
		const QString wanted = IsParamTestLoaded() ? QString::fromStdString(BuildNameOrDefault(*m_settings)) : previous;
		if (IsParamTestLoaded() && m_buildCombo->findText(wanted) < 0)
			m_buildCombo->addItem(wanted);

		const int wantedIndex = m_buildCombo->findText(wanted);
		m_buildCombo->setCurrentIndex(wantedIndex >= 0 ? wantedIndex : 0);
	}

	{
		const bool startsFromSegment = IsParamTestLoaded() && EditedParamTest().start.mode == ParamTestStart::Mode::Segment;
		QSignalBlocker freshBlocker(m_startFreshRadio);
		QSignalBlocker segmentBlocker(m_startSegmentRadio);
		m_startSegmentRadio->setChecked(startsFromSegment);
		m_startFreshRadio->setChecked(!startsFromSegment);
	}

	RefreshStartStageCombo();
}

void ParamTestingWidget::RefreshStartStageCombo()
{
	QSignalBlocker blocker(m_startStageCombo);
	const QString previous = m_startStageCombo->currentText();
	m_startStageCombo->clear();
	m_startStageCombo->addItem(AllStagesLabel);

	for (const std::string& stage : m_catalog->TrainingStages(m_buildCombo->currentText().toStdString()))
		m_startStageCombo->addItem(QString::fromStdString(stage));

	const int previousIndex = m_startStageCombo->findText(previous);
	m_startStageCombo->setCurrentIndex(previousIndex >= 0 ? previousIndex : 0);

	RefreshStartSegmentCombo();
}

void ParamTestingWidget::RefreshStartSegmentCombo()
{
	QSignalBlocker blocker(m_startSegmentCombo);
	const QStringList previous = m_startSegmentCombo->currentData().toStringList();
	m_startSegmentCombo->clear();

	const QString stageFilter = m_startStageCombo->currentText() == AllStagesLabel ? QString() : m_startStageCombo->currentText();
	const bool includeInactive = false;
	std::vector<RocketForge::SegmentVersionSummary> versions =
		m_catalog->Versions(m_buildCombo->currentText().toStdString(), stageFilter.toStdString(), includeInactive);

	std::sort(
		versions.begin(),
		versions.end(),
		[](const RocketForge::SegmentVersionSummary& a, const RocketForge::SegmentVersionSummary& b) {
			if (a.updatedAt != b.updatedAt)
				return a.updatedAt > b.updatedAt;
			if (a.latestTimesteps != b.latestTimesteps)
				return a.latestTimesteps > b.latestTimesteps;
			return a.id > b.id;
		}

	);

	for (const RocketForge::SegmentVersionSummary& version : versions) {
		if (version.modelCount <= 0)
			continue;

		const QString stageName = QString::fromStdString(version.stageName);
		const QString segmentId = QString::fromStdString(version.id);
		const QString label = QString("%1 / %2 (%3)").arg(stageName, segmentId, ForgeGUI::FormatTimesteps(version.latestTimesteps));
		m_startSegmentCombo->addItem(label, QStringList{ stageName, segmentId });
	}

	QStringList wanted = previous;
	if (IsParamTestLoaded() && EditedParamTest().start.mode == ParamTestStart::Mode::Segment) {
		const ParamTestStart& start = EditedParamTest().start;
		wanted = { QString::fromStdString(start.sourceStage), QString::fromStdString(start.sourceSegmentId) };

		// A start segment this build does not list stays visible, so the validation error has something to point at.
		if (!start.sourceSegmentId.empty() && m_startSegmentCombo->findData(wanted) < 0)
			m_startSegmentCombo->addItem(QString("%1 / %2 (not found)").arg(wanted[0], wanted[1]), wanted);
	}

	const int wantedIndex = m_startSegmentCombo->findData(wanted);
	m_startSegmentCombo->setCurrentIndex(wantedIndex >= 0 ? wantedIndex : 0);
}

void ParamTestingWidget::OnStartModeToggled()
{
	if (!IsParamTestLoaded() || IsReadOnly())
		return;

	ParamTestStart& start = EditedParamTest().start;
	start = {};

	if (m_startSegmentRadio->isChecked()) {
		start.mode = ParamTestStart::Mode::Segment;
		const QStringList selected = m_startSegmentCombo->currentData().toStringList();

		if (selected.size() == 2) {
			start.sourceStage = selected[0].toStdString();
			start.sourceSegmentId = selected[1].toStdString();
		}
	}

	OnModelEdited();
}

void ParamTestingWidget::OnBuildChanged()
{
	RefreshStartStageCombo();

	if (!IsParamTestLoaded() || IsReadOnly())
		return;

	m_settings->buildName = m_buildCombo->currentText().toStdString();
	OnStartSegmentChanged();
	OnModelEdited();
}

void ParamTestingWidget::OnStartSegmentChanged()
{
	if (!IsParamTestLoaded() || IsReadOnly() || EditedParamTest().start.mode != ParamTestStart::Mode::Segment)
		return;

	const QStringList selected = m_startSegmentCombo->currentData().toStringList();
	ParamTestStart& start = EditedParamTest().start;
	start.sourceStage = selected.size() == 2 ? selected[0].toStdString() : std::string();
	start.sourceSegmentId = selected.size() == 2 ? selected[1].toStdString() : std::string();

	OnModelEdited();
}

QString ParamTestingWidget::CurrentStartSegmentId() const
{
	const QStringList data = m_startSegmentCombo->currentData().toStringList();
	return data.size() == 2 ? data[1] : QString();
}

uint64_t ParamTestingWidget::StartSegmentTimesteps() const
{
	if (!IsParamTestLoaded())
		return 0;

	const ParamTestStart& start = m_settings->paramTest->start;
	if (start.mode != ParamTestStart::Mode::Segment || start.sourceSegmentId.empty())
		return 0;

	return InspectSegmentFromDisk(m_settings->agentName, BuildNameOrDefault(*m_settings), start.sourceSegmentId).latestTimesteps;
}

/**************** Chain and arms ****************/

QStringList ParamTestingWidget::CompatibleStageNames() const
{
	std::unique_ptr<Agent> agent = AgentRegistry::Create(m_agentName.toStdString());
	const std::vector<std::string> stages = agent
		? RocketForge::StageRegistry::GetCompatibleStages(*agent)
		: RocketForge::StageRegistry::GetAvailableStages();

	QStringList result;
	for (const std::string& stage : stages)
		result << QString::fromStdString(stage);

	return result;
}

QStringList ParamTestingWidget::ChainStageNames() const
{
	QStringList stageNames;
	if (!IsParamTestLoaded())
		return stageNames;

	for (const ParamTestChainStage& stage : m_settings->paramTest->chain) {
		const QString stageName = QString::fromStdString(stage.stageName);
		if (!stageNames.contains(stageName))
			stageNames << stageName;
	}

	return stageNames;
}

const std::vector<OverrideChoice>& ParamTestingWidget::OverrideChoicesFor(const QStringList& stageNames)
{
	const QString key = stageNames.join('\n');
	auto found = m_overrideChoices.find(key);
	if (found == m_overrideChoices.end())
		found = m_overrideChoices.emplace(key, BuildOverrideChoices(m_agentName, stageNames)).first;

	return found->second;
}

void ParamTestingWidget::RebuildRows()
{
	ClearLayout(m_chainListLayout);
	ClearLayout(m_armListLayout);
	m_chainRows.clear();
	m_armRows.clear();

	if (!IsParamTestLoaded())
		return;

	m_chainExpanded.resize(EditedParamTest().chain.size(), false);
	m_armExpanded.resize(EditedParamTest().arms.size(), false);

	for (int index = 0; index < static_cast<int>(EditedParamTest().chain.size()); index++)
		BuildChainRow(index);

	for (int index = 0; index < static_cast<int>(EditedParamTest().arms.size()); index++)
		BuildArmRow(index);
}

void ParamTestingWidget::BuildChainRow(int index)
{
	const ParamTestChainStage& stage = EditedParamTest().chain[index];
	const int chainLength = static_cast<int>(EditedParamTest().chain.size());
	const QString stageName = QString::fromStdString(stage.stageName);

	ChainRow row;
	row.group = new QGroupBox(QString("Stage %1").arg(index + 1), m_chainGroup);
	const QString color = RowColors[index % RowColors.size()];
	SetParamTestingGroupStyle(row.group, color, color);
	auto* rowLayout = new QVBoxLayout(row.group);
	auto* fieldsLayout = new QGridLayout();

	QStringList stageNames = CompatibleStageNames();
	if (!stageName.isEmpty() && !stageNames.contains(stageName))
		stageNames.prepend(stageName);

	row.stageCombo = new QComboBox(row.group);
	row.stageCombo->addItems(stageNames);
	row.stageCombo->setCurrentIndex(row.stageCombo->findText(stageName));

	row.targetSpin = new TimestepSpinBox(row.group);
	row.targetSpin->setDecimals(3);
	row.targetSpin->setRange(0.0, 1'000'000.0);
	row.targetSpin->setValue(static_cast<double>(stage.targetTotalTimesteps) / TimestepsPerMillion);
	row.targetSpin->setToolTip("Total timesteps at which this stage ends, for every arm.");

	row.modsLabel = new QLabel(ModsSummary(stage.parameterOverrides), row.group);
	row.modsLabel->setToolTip("Overrides every arm applies in this stage");

	row.detailsButton = MakeRowButton("rowSettingsButton", "Show shared overrides", row.group);
	row.detailsButton->setIcon(style()->standardIcon(QStyle::SP_FileDialogDetailedView));
	row.detailsButton->setCheckable(true);
	row.detailsButton->setChecked(m_chainExpanded[index]);
	QToolButton* moveUpButton = MakeRowButton("rowMoveUpButton", "Move up", row.group);
	moveUpButton->setIcon(MakeChevronIcon(true));
	moveUpButton->setEnabled(index > 0);
	QToolButton* moveDownButton = MakeRowButton("rowMoveDownButton", "Move down", row.group);
	moveDownButton->setIcon(MakeChevronIcon(false));
	moveDownButton->setEnabled(index + 1 < chainLength);
	QToolButton* removeButton = MakeRowButton("rowDeleteButton", "Remove stage", row.group);
	removeButton->setText("X");

	auto* buttonsLayout = new QHBoxLayout();
	buttonsLayout->setSpacing(RowActionButtonSpacing);
	buttonsLayout->addWidget(row.modsLabel);
	buttonsLayout->addWidget(row.detailsButton);
	buttonsLayout->addWidget(moveUpButton);
	buttonsLayout->addWidget(moveDownButton);
	buttonsLayout->addWidget(removeButton);

	fieldsLayout->addWidget(new QLabel("Training Stage:", row.group), 0, 0);
	fieldsLayout->addWidget(row.stageCombo, 0, 1);
	fieldsLayout->addWidget(new QLabel("Target:", row.group), 0, 2);
	fieldsLayout->addWidget(row.targetSpin, 0, 3);
	fieldsLayout->addLayout(buttonsLayout, 0, 4);
	fieldsLayout->setColumnStretch(1, 1);
	rowLayout->addLayout(fieldsLayout);

	if (m_chainExpanded[index]) {
		row.overridesEditor = new ParamTestOverrideEditor(OverrideChoicesFor({ stageName }), stage.parameterOverrides, row.group);
		rowLayout->addWidget(row.overridesEditor);

		connect(row.overridesEditor, &ParamTestOverrideEditor::OverridesChanged, this, [this, index]() {
			EditedParamTest().chain[index].parameterOverrides = m_chainRows[index].overridesEditor->Overrides();
			m_chainRows[index].modsLabel->setText(ModsSummary(EditedParamTest().chain[index].parameterOverrides));
			OnModelEdited();
		});
	}

	connect(row.stageCombo, &QComboBox::currentTextChanged, this, [this, index](const QString& text) {
		EditedParamTest().chain[index].stageName = text.toStdString();

		// The override choices list the stage's own rewards.
		if (m_chainExpanded[index])
			RebuildRows();

		OnModelEdited();
	});
	connect(row.targetSpin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this, index](double millions) {
		EditedParamTest().chain[index].targetTotalTimesteps = MillionsToTimesteps(millions);
		OnModelEdited();
	});
	connect(row.detailsButton, &QToolButton::toggled, this, [this, index](bool checked) {
		m_chainExpanded[index] = checked;
		RebuildRows();
	});

	// Each arm records one segment per chain stage, so its slots move with the stages.
	auto moveStage = [this](int from, int to) {
		ParamTestSettings& paramTest = EditedParamTest();
		std::swap(paramTest.chain[from], paramTest.chain[to]);
		m_chainExpanded.swap(m_chainExpanded[from], m_chainExpanded[to]);

		for (ParamTestArm& arm : paramTest.arms) {
			arm.segmentIds.resize(paramTest.chain.size());
			std::swap(arm.segmentIds[from], arm.segmentIds[to]);
		}

		RebuildRows();
		OnModelEdited();
	};

	connect(moveUpButton, &QToolButton::clicked, this, [moveStage, index]() { moveStage(index, index - 1); });
	connect(moveDownButton, &QToolButton::clicked, this, [moveStage, index]() { moveStage(index, index + 1); });
	connect(removeButton, &QToolButton::clicked, this, [this, index]() {
		ParamTestSettings& paramTest = EditedParamTest();
		paramTest.chain.erase(paramTest.chain.begin() + index);
		m_chainExpanded.erase(m_chainExpanded.begin() + index);

		for (ParamTestArm& arm : paramTest.arms) {
			if (index < static_cast<int>(arm.segmentIds.size()))
				arm.segmentIds.erase(arm.segmentIds.begin() + index);
		}

		RebuildRows();
		OnModelEdited();
	});

	m_chainListLayout->addWidget(row.group);
	m_chainRows.push_back(row);
}

void ParamTestingWidget::BuildArmRow(int index)
{
	const ParamTestArm& arm = EditedParamTest().arms[index];

	ArmRow row;
	row.group = new QGroupBox(QString("Arm %1").arg(index + 1), m_armsGroup);
	const QString color = RowColors[index % RowColors.size()];
	SetParamTestingGroupStyle(row.group, color, color);
	auto* rowLayout = new QVBoxLayout(row.group);
	auto* fieldsLayout = new QGridLayout();

	row.nameEdit = new QLineEdit(QString::fromStdString(arm.name), row.group);
	row.nameEdit->setToolTip("The arm's label, branch name, and benchmark label.");
	row.notesEdit = new QLineEdit(QString::fromStdString(arm.notes), row.group);
	row.notesEdit->setPlaceholderText("Optional notes saved with each segment...");
	row.stateLabel = new QLabel(row.group);
	row.segmentsLabel = new QLabel(row.group);
	row.segmentsLabel->setToolTip("One segment per chain stage: recorded ids, then planned ids in parentheses.");
	row.segmentsLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
	row.modsLabel = new QLabel(ModsSummary(arm.parameterOverrides), row.group);
	row.modsLabel->setToolTip("Overrides this arm applies on top of the chain's");

	row.detailsButton = MakeRowButton("rowSettingsButton", "Show the arm's overrides", row.group);
	row.detailsButton->setIcon(style()->standardIcon(QStyle::SP_FileDialogDetailedView));
	row.detailsButton->setCheckable(true);
	row.detailsButton->setChecked(m_armExpanded[index]);
	QToolButton* removeButton = MakeRowButton("rowDeleteButton", "Remove arm", row.group);
	removeButton->setText("X");
	row.resetButton = new QPushButton("Reset", row.group);
	row.resetButton->setToolTip("Clear this arm's recorded segments. Segments on disk are kept.");

	auto* buttonsLayout = new QHBoxLayout();
	buttonsLayout->setSpacing(RowActionButtonSpacing);
	buttonsLayout->addWidget(row.modsLabel);
	buttonsLayout->addWidget(row.resetButton);
	buttonsLayout->addWidget(row.detailsButton);
	buttonsLayout->addWidget(removeButton);

	fieldsLayout->addWidget(new QLabel("Name:", row.group), 0, 0);
	fieldsLayout->addWidget(row.nameEdit, 0, 1);
	fieldsLayout->addLayout(buttonsLayout, 0, 2);
	fieldsLayout->addWidget(new QLabel("Notes:", row.group), 1, 0);
	fieldsLayout->addWidget(row.notesEdit, 1, 1, 1, 2);
	fieldsLayout->addWidget(new QLabel("Progress:", row.group), 2, 0);
	fieldsLayout->addWidget(row.stateLabel, 2, 1, 1, 2);
	fieldsLayout->addWidget(new QLabel("Segments:", row.group), 3, 0);
	fieldsLayout->addWidget(row.segmentsLabel, 3, 1, 1, 2);
	fieldsLayout->setColumnStretch(1, 1);
	rowLayout->addLayout(fieldsLayout);

	if (m_armExpanded[index]) {
		row.overridesEditor = new ParamTestOverrideEditor(OverrideChoicesFor(ChainStageNames()), arm.parameterOverrides, row.group);
		rowLayout->addWidget(row.overridesEditor);

		connect(row.overridesEditor, &ParamTestOverrideEditor::OverridesChanged, this, [this, index]() {
			EditedParamTest().arms[index].parameterOverrides = m_armRows[index].overridesEditor->Overrides();
			m_armRows[index].modsLabel->setText(ModsSummary(EditedParamTest().arms[index].parameterOverrides));
			OnModelEdited();
		});
	}

	connect(row.nameEdit, &QLineEdit::textChanged, this, [this, index](const QString& text) {
		EditedParamTest().arms[index].name = text.trimmed().toStdString();
		OnModelEdited();
	});
	connect(row.notesEdit, &QLineEdit::textChanged, this, [this, index](const QString& text) {
		EditedParamTest().arms[index].notes = text.trimmed().toStdString();
		OnModelEdited();
	});
	connect(row.detailsButton, &QToolButton::toggled, this, [this, index](bool checked) {
		m_armExpanded[index] = checked;
		RebuildRows();
		RefreshArmStatus();
	});
	connect(row.resetButton, &QPushButton::clicked, this, [this, index]() { OnResetArmClicked(index); });
	connect(removeButton, &QToolButton::clicked, this, [this, index]() {
		EditedParamTest().arms.erase(EditedParamTest().arms.begin() + index);
		m_armExpanded.erase(m_armExpanded.begin() + index);
		RebuildRows();
		OnModelEdited();
	});

	m_armListLayout->addWidget(row.group);
	m_armRows.push_back(row);
}

void ParamTestingWidget::AddChainStage()
{
	if (!IsParamTestLoaded() || IsReadOnly())
		return;

	std::vector<ParamTestChainStage>& chain = EditedParamTest().chain;
	const QStringList stageNames = CompatibleStageNames();
	const uint64_t step = MillionsToTimesteps(m_targetStepSpin->value());

	ParamTestChainStage stage;
	if (!chain.empty()) {
		stage.stageName = chain.back().stageName;
		stage.targetTotalTimesteps = chain.back().targetTotalTimesteps + step;
	} else {
		stage.stageName = stageNames.isEmpty() ? std::string() : stageNames.front().toStdString();
		stage.targetTotalTimesteps = StartSegmentTimesteps() + step;
	}

	chain.push_back(stage);
	RebuildRows();
	OnModelEdited();
}

void ParamTestingWidget::AddArm()
{
	if (!IsParamTestLoaded() || IsReadOnly())
		return;

	std::vector<ParamTestArm>& arms = EditedParamTest().arms;
	const auto nameTaken = [&arms](const std::string& name) {
		return std::any_of(arms.begin(), arms.end(), [&name](const ParamTestArm& arm) { return arm.name == name; });
	};

	ParamTestArm arm;
	for (size_t number = arms.size() + 1; arm.name.empty() || nameTaken(arm.name); ++number)
		arm.name = "arm " + std::to_string(number);

	arms.push_back(arm);
	RebuildRows();
	OnModelEdited();
}

void ParamTestingWidget::FillChainTargets()
{
	if (!IsParamTestLoaded() || IsReadOnly())
		return;

	const uint64_t start = StartSegmentTimesteps();
	const uint64_t step = MillionsToTimesteps(m_targetStepSpin->value());
	std::vector<ParamTestChainStage>& chain = EditedParamTest().chain;

	for (size_t index = 0; index < chain.size(); ++index)
		chain[index].targetTotalTimesteps = start + step * (index + 1);

	RebuildRows();
	OnModelEdited();
}

/**************** Model state ****************/

ParamTestSettings& ParamTestingWidget::EditedParamTest()
{
	return *m_settings->paramTest;
}

bool ParamTestingWidget::IsParamTestLoaded() const
{
	return m_settings.has_value() && m_settings->paramTest.has_value();
}

bool ParamTestingWidget::IsReadOnly() const
{
	const bool loadedIsRunning = !m_runningPreset.isEmpty() && m_runningAgent == m_agentName && m_runningPreset == m_presetName;
	return !IsParamTestLoaded() || loadedIsRunning;
}

ForgeSettings ParamTestingWidget::CurrentSettings() const
{
	if (!m_settings.has_value()) {
		ForgeSettings empty;
		empty.agentName = m_agentName.toStdString();
		return empty;
	}

	ForgeSettings settings = *m_settings;
	ExpandParamTest(settings);
	return settings;
}

void ParamTestingWidget::OnModelEdited()
{
	if (IsReadOnly())
		return;

	m_saveDebounceTimer->start();
	Revalidate();
	RefreshArmStatus();
	UpdateInputState();
}

void ParamTestingWidget::Revalidate()
{
	m_validationErrors.clear();
	if (!IsParamTestLoaded())
		return;

	try {
		for (const std::string& error : ForgeGUI::ValidateSettingsForStart(CurrentSettings()))
			m_validationErrors << QString::fromStdString(error);
	} catch (const std::exception& error) {
		m_validationErrors << QString::fromUtf8(error.what());
	}
}

void ParamTestingWidget::RefreshArmStatus()
{
	if (!IsParamTestLoaded())
		return;

	const ForgeSettings settings = CurrentSettings();
	std::vector<QueuePlanEntry> plan;

	// An invalid param test may not plan at all; its arms then show their recorded slots alone.
	if (m_validationErrors.isEmpty()) {
		try {
			plan = PlanQueue(settings);
		} catch (const std::exception&) {
			plan.clear();
		}
	}

	const std::vector<ParamTestArmStatus> statuses = DescribeParamTestArms(settings, plan);
	const size_t chainLength = settings.paramTest->chain.size();

	for (size_t index = 0; index < m_armRows.size() && index < statuses.size(); ++index) {
		const ParamTestArm& arm = settings.paramTest->arms[index];
		m_armRows[index].stateLabel->setText(ArmStateText(statuses[index], chainLength));
		m_armRows[index].segmentsLabel->setText(ArmSegmentsText(arm, statuses[index]));
		m_armRows[index].resetButton->setEnabled(!IsReadOnly() && ArmHasProgress(arm));
	}
}

void ParamTestingWidget::UpdateInputState()
{
	const bool loaded = IsParamTestLoaded();
	const bool readOnly = IsReadOnly();
	const bool startsFromSegment = loaded && EditedParamTest().start.mode == ParamTestStart::Mode::Segment;

	m_startGroup->setEnabled(!readOnly);
	m_chainGroup->setEnabled(!readOnly);
	m_armsGroup->setEnabled(!readOnly);
	m_startStageCombo->setEnabled(startsFromSegment);
	m_startSegmentCombo->setEnabled(startsFromSegment);
	m_benchmarkGamesSpin->setEnabled(m_runBenchmarkCheck->isChecked());

	const bool anyArmProgress = loaded && std::any_of(EditedParamTest().arms.begin(), EditedParamTest().arms.end(), ArmHasProgress);
	m_resetAllButton->setEnabled(!readOnly && anyArmProgress);
	m_setupBenchmarkButton->setEnabled(!readOnly && !m_benchmarkRunning);
	m_setupBenchmarkButton->setToolTip(
		m_benchmarkRunning ? "A model benchmark is running, and it keeps its own setup."
						   : "Write the finished arms into the Model Benchmark setup."
	);

	const bool anotherRun = m_externalRunActive || !m_runningPreset.isEmpty();
	m_runButton->setEnabled(!readOnly && !anotherRun && m_validationErrors.isEmpty());
	m_runButton->setToolTip(anotherRun ? "Another run is in progress." : m_validationErrors.join('\n'));

	m_validationLabel->setVisible(loaded && !m_validationErrors.isEmpty());
	m_validationLabel->setText(m_validationErrors.isEmpty() ? QString() : QString::fromUtf8("• ") + m_validationErrors.join(QString::fromUtf8("\n• ")));

	QString notice;
	if (m_agentName.isEmpty())
		notice = "Select an agent.";
	else if (m_presetName.isEmpty())
		notice = "This agent has no param-test preset. Create one with New Param Test.";
	else if (!m_loadError.isEmpty())
		notice = QString("Preset %1 cannot be loaded:\n%2").arg(m_presetName, m_loadError);
	else if (!loaded)
		notice = QString("Preset %1 is a stage queue, not a param test. Edit it in the Training tab.").arg(m_presetName);
	else if (readOnly)
		notice = "This param test is running. It is read-only until the run ends.";

	m_noticeLabel->setText(notice);
	m_noticeLabel->setVisible(!notice.isEmpty());
}

bool ParamTestingWidget::WriteSettings(ForgeSettings& settings, const std::optional<std::string>& resetArmName, QString* error)
{
	std::unique_ptr<TrainingBuildLock> buildLock;
	std::unique_ptr<SettingsFileLock> settingsLock;

	try {
		// A run in this process holds its build's lock throughout but only ever writes its own preset,
		// so another preset of that build is saved without that lock.
		const std::filesystem::path buildRoot = ForgeGUI::TrainingBuildRoot(settings);
		const bool isRunningPreset = m_runningAgent == m_agentName && m_runningPreset == m_presetName;
		const bool ownRunHoldsBuild = !m_runningBuildRoot.empty() && !isRunningPreset && buildRoot == m_runningBuildRoot;

		// Taking the lock would create the folder of a build that this agent doesn't have.
		if (!ownRunHoldsBuild && std::filesystem::exists(buildRoot))
			buildLock = std::make_unique<TrainingBuildLock>(buildRoot);

		settingsLock = std::make_unique<SettingsFileLock>(GetPresetSettingsPath(m_agentName.toStdString(), m_presetName.toStdString()));
	} catch (const std::exception& lockError) {
		*error = QString::fromUtf8(lockError.what());
		return false;
	}

	std::string saveError;
	try {
		const std::filesystem::path path = GetPresetSettingsPath(m_agentName.toStdString(), m_presetName.toStdString());

		if (!std::filesystem::exists(path)) {
			*error = "the preset was renamed or deleted; select it again.";
			return false;
		}

		// Runs and remote-sync merges record arm progress in the file while it is open here, so the file's bookkeeping wins.
		const ForgeSettingsLoadResult onDisk = LoadForgeSettings(path);
		if (!onDisk.ok || !onDisk.value.paramTest.has_value()) {
			*error = "the preset file is no longer a readable param test; select the preset again to reload it.";
			return false;
		}

		AdoptRecordedParamTestProgress(*settings.paramTest, *onDisk.value.paramTest);

		if (resetArmName.has_value()) {
			ExpandParamTest(settings);

			if (!ResetParamTestProgress(settings, *resetArmName)) {
				*error = QString("No arm is named %1.").arg(QString::fromStdString(*resetArmName));
				return false;
			}
		}

		if (RocketForge::JsonSaveToFile(settings, path, &saveError))
			return true;
	} catch (const std::exception& pathError) {
		saveError = pathError.what();
	}

	*error = QString::fromStdString(saveError);
	return false;
}

bool ParamTestingWidget::SaveEdits(QString* error)
{
	if (IsReadOnly())
		return true;

	ForgeSettings settings = *m_settings;
	QString saveError;
	if (!WriteSettings(settings, std::nullopt, &saveError)) {
		SetStatus("Param test not saved: " + saveError, true);
		if (error)
			*error = saveError;

		return false;
	}

	m_settings = std::move(settings);
	SetStatus("Saved.");
	RefreshArmStatus();
	UpdateInputState();

	emit PresetSaved(m_agentName, m_presetName);
	return true;
}

bool ParamTestingWidget::FlushPendingSave(QString* error)
{
	if (!m_saveDebounceTimer->isActive())
		return true;

	m_saveDebounceTimer->stop();
	return SaveEdits(error);
}

void ParamTestingWidget::SetStatus(const QString& text, bool isError)
{
	m_statusLabel->setText(text);
	m_statusLabel->setStyleSheet(isError ? QString("color: %1;").arg(ErrorColor) : QString());
}

void ParamTestingWidget::SetRunningPreset(const QString& agentName, const QString& presetName)
{
	const bool loadedWasRunning = !m_runningPreset.isEmpty() && m_runningAgent == m_agentName && m_runningPreset == m_presetName;

	if (!presetName.isEmpty() && agentName == m_agentName && presetName == m_presetName)
		FlushPendingSave();

	m_runningAgent = presetName.isEmpty() ? QString() : agentName;
	m_runningPreset = presetName;
	m_runningBuildRoot.clear();

	// The run records its progress in the preset's file, so a finished run's preset is read back.
	if (loadedWasRunning && !IsReadOnly()) {
		LoadPreset(m_agentName, m_presetName);
		return;
	}

	UpdateInputState();
	RefreshArmStatus();
}

void ParamTestingWidget::SetRunHoldsBuildLock()
{
	if (m_runningPreset.isEmpty() || !m_runningBuildRoot.empty())
		return;

	try {
		ForgeSettingsLoadResult running = LoadForgeSettings(GetPresetSettingsPath(m_runningAgent.toStdString(), m_runningPreset.toStdString()));
		if (running.ok) {
			running.value.agentName = m_runningAgent.toStdString();
			m_runningBuildRoot = ForgeGUI::TrainingBuildRoot(running.value);
		}
	} catch (const std::exception&) {
		m_runningBuildRoot.clear();
	}
}

void ParamTestingWidget::SetExternalRunActive(bool active)
{
	m_externalRunActive = active;
	UpdateInputState();
}

void ParamTestingWidget::SetBenchmarkRunning(bool running) {
	m_benchmarkRunning = running;
	UpdateInputState();
}

bool ParamTestingWidget::RunBenchmarkAfter() const
{
	return m_runBenchmarkCheck->isChecked();
}

void ParamTestingWidget::RunCompleted(bool benchmarkSetupWritten, const QString& benchmarkSetupError)
{
	if (!benchmarkSetupWritten) {
		SetStatus("Model Benchmark setup not written: " + benchmarkSetupError, true);
		return;
	}

	QString gamesError;
	if (SaveBenchmarkGamesPerMode(&gamesError))
		SetStatus("Param test finished; the Model Benchmark is set up with its finished arms.");
	else
		SetStatus("Param test finished, but the games per team size were not saved: " + gamesError, true);

	emit BenchmarkSetupReady();
	if (RunBenchmarkAfter())
		emit BenchmarkRunRequested();
}

void ParamTestingWidget::SetColorsEnabled(bool enabled)
{
	const QList<QGroupBox*> groups = findChildren<QGroupBox*>();
	for (QGroupBox* group : groups) {
		const QVariant borderColor = group->property(ParamTestingBorderColorProperty);
		const QVariant accentColor = group->property(ParamTestingAccentColorProperty);
		if (!borderColor.isValid() || !accentColor.isValid())
			continue;

		group->setStyleSheet(ForgeGUI::ApplyColorPreference(
			ParamTestingGroupStyle(borderColor.toString(), accentColor.toString()),
			enabled));
	}
}

/**************** Actions ****************/

void ParamTestingWidget::OnRunClicked()
{
	QString error;
	if (!FlushPendingSave(&error)) {
		QMessageBox::warning(this, "Cannot Start Param Test", "The preset could not be saved:\n" + error);
		return;
	}

	if (!m_validationErrors.isEmpty())
		return;

	emit RunRequested(m_agentName, m_presetName);
}

void ParamTestingWidget::OnResetAllClicked()
{
	const QMessageBox::StandardButton answer = QMessageBox::question(this, "Reset Progress",
		QString("Clear the recorded segments of every arm of %1? The arms will train from the start on the next run. "
				"Segments on disk are kept.").arg(m_presetName));

	if (answer != QMessageBox::Yes)
		return;

	QString error;
	if (!ResetProgressNow({}, &error))
		QMessageBox::warning(this, "Reset Progress", error);
}

void ParamTestingWidget::OnResetArmClicked(int armIndex)
{
	if (!IsParamTestLoaded() || armIndex < 0 || armIndex >= static_cast<int>(EditedParamTest().arms.size()))
		return;

	const QString armName = QString::fromStdString(EditedParamTest().arms[armIndex].name);
	const QMessageBox::StandardButton answer = QMessageBox::question(this, "Reset Arm",
		QString("Clear the recorded segments of arm %1? It will train from the start on the next run. "
				"Segments on disk are kept.").arg(armName));

	if (answer != QMessageBox::Yes)
		return;

	QString error;
	if (!ResetProgressNow(armName, &error))
		QMessageBox::warning(this, "Reset Arm", error);
}

bool ParamTestingWidget::ResetProgressNow(const QString& armName, QString* error)
{
	if (!IsParamTestLoaded() || IsReadOnly()) {
		*error = "No editable param test is loaded.";
		return false;
	}

	ForgeSettings settings = *m_settings;
	if (!WriteSettings(settings, armName.toStdString(), error))
		return false;

	m_saveDebounceTimer->stop();
	m_settings = std::move(settings);
	SetStatus(armName.isEmpty() ? "Progress reset." : QString("Arm %1 reset.").arg(armName));

	RebuildRows();
	Revalidate();
	RefreshArmStatus();
	UpdateInputState();

	emit PresetSaved(m_agentName, m_presetName);
	return true;
}

void ParamTestingWidget::OnSetUpBenchmarkClicked()
{
	QString error;
	if (!SetUpBenchmarkNow(&error))
		QMessageBox::warning(this, "Set Up Benchmark", error);
}

bool ParamTestingWidget::SetUpBenchmarkNow(QString* error)
{
	if (!IsParamTestLoaded()) {
		*error = "No param test is loaded.";
		return false;
	}

	ParamTestBenchmarkSetup setup;
	try {
		setup = BuildParamTestBenchmarkSetup(CurrentSettings());
	} catch (const std::exception& setupError) {
		*error = QString::fromUtf8(setupError.what());
		return false;
	}

	QStringList excluded;
	for (const std::string& arm : setup.excludedArms)
		excluded << QString::fromStdString(arm);

	const QString leftOut = excluded.isEmpty() ? QString() : "\nLeft out: " + excluded.join("; ");

	std::string writeError;
	if (!WriteParamTestBenchmarkSetup(setup, m_benchmarkSettingsPath, &writeError)) {
		*error = QString::fromStdString(writeError) + leftOut;
		return false;
	}

	QString status = QString("Benchmark set up with %1 finished arm(s).").arg(setup.finishedArms) + leftOut;

	QString gamesError;
	const bool gamesSaved = SaveBenchmarkGamesPerMode(&gamesError);
	if (!gamesSaved)
		status += "\nGames per team size not saved: " + gamesError;

	SetStatus(status, !gamesSaved);
	emit BenchmarkSetupReady();
	return true;
}

bool ParamTestingWidget::SaveBenchmarkGamesPerMode(QString* error)
{
	ModelBenchmarkSettingsLoadResult benchmarkSettings = LoadModelBenchmarkSettings(m_benchmarkSettingsPath);
	std::string gamesError;
	if (!benchmarkSettings.ok) {
		for (const RocketForge::JsonError& loadError : benchmarkSettings.errors)
			gamesError += (gamesError.empty() ? "" : "; ") + loadError.ToString();
	} else {
		benchmarkSettings.value.maxGamesPerMode = m_benchmarkGamesSpin->value();
		if (!RocketForge::JsonSaveToFile(benchmarkSettings.value, m_benchmarkSettingsPath, &gamesError) && gamesError.empty())
			gamesError = "the benchmark setup file could not be written.";
	}

	*error = QString::fromStdString(gamesError);
	return gamesError.empty();
}
