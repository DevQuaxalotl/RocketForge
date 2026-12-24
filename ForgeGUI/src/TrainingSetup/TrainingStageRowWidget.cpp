#include "TrainingStageRowWidget.h"
#include "TimestepSpinBox.h"
#include "TrainOnGroup.h"
#include "TransferTargetHint.h"
#include "FormatUtils.h"
#include "ThemeUtils.h"
#include "WheelEventFilter.h"
#include "Widgets/ElidedLabel.h"

#include <StageRegistry.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <ForgeTraining.h>
#include <TrainingStage.h>
#include <TrainingSetup/VersionManagement.h>
#include <StageQueue/StageQueueRunner.h>
#include <TrainingSetup/SegmentVersioning.h>

#include <QButtonGroup>
#include <QCheckBox>
#include <QColor>
#include <QEvent>
#include <QFontMetrics>
#include <QComboBox>
#include <AgentModelPaths.h>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QIcon>
#include <QLabel>
#include <QLineEdit>
#include <QPainter>
#include <QPen>
#include <QPushButton>
#include <QRadioButton>
#include <QSignalBlocker>
#include <QSize>
#include <QSpinBox>
#include <QStyle>
#include <QTextEdit>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <optional>

using namespace RocketForgeTraining;

namespace
{
	constexpr int SegmentStageRole = Qt::UserRole + 1;
	constexpr int SegmentBranchRole = Qt::UserRole + 2;

	// True on the stage list's entry for a saved stage that isn't registered.
	constexpr int UnknownStageRole = Qt::UserRole + 3;

	constexpr const char* AllStagesLabel = "All Stages";
	constexpr int RowActionButtonSize = 24;
	constexpr int TargetStepButtonSize = 24;
	constexpr int TargetStepButtonGap = 2;
	constexpr int TargetSpinExtraWidth = 50;
	constexpr int StageNameComboMinWidth = 190;
	constexpr int CrowdedStageNameComboMinWidth = 110;
	constexpr const char* CurrentTimestepsWidthProbe = "Cur: 999.9M";
	constexpr const char* EtaWidthProbe = "ETA: ~99m 59s";
	constexpr const char* VersionWidthProbe = "Will continue: v999.99";
	constexpr int LiveProgressColumnPad = 12;
	constexpr int VersionColumnPad = 38;
	constexpr int TeacherSummaryGap = 12;

	QString SegmentDisplayLabel(const RocketForge::SegmentVersionSummary& segment) {
		QString label = QString::fromStdString(segment.id);
		if (segment.latestTimesteps > 0)
			label += QString(" - %1").arg(ForgeGUI::FormatTimesteps(segment.latestTimesteps));
		if (!segment.stageName.empty())
			label += QString(" - %1").arg(QString::fromStdString(segment.stageName));
		return label;
	}

	bool SegmentExists(const QString& agentName, const QString& buildName, const QString& segmentId) {
		return InspectSegmentFromDisk(agentName.toStdString(), buildName.toStdString(), segmentId.toStdString()).segmentExists;
	}

	QString NormalizeBranchName(const QString& branchName)
	{
		const QString trimmed = branchName.trimmed();
		return trimmed.isEmpty() ? QString("main") : trimmed;
	}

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

	void AddUniqueBranchName(QStringList& branchNames, const QString& branchName)
	{
		const QString normalized = NormalizeBranchName(branchName);
		if (!branchNames.contains(normalized, Qt::CaseSensitive))
			branchNames.append(normalized);
	}
}

// ─────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────

TrainingStageRowWidget::TrainingStageRowWidget(QWidget* parent)
	: QWidget(parent)
{
	auto* rootLayout = new QVBoxLayout(this);
	rootLayout->setContentsMargins(0, 0, 0, 0);
	rootLayout->setSpacing(0);

	// ── Header ──────────────────────────────
	auto* headerWidget = new QWidget(this);
	auto* headerColumn = new QVBoxLayout(headerWidget);
	headerColumn->setContentsMargins(4, 4, 4, 4);
	headerColumn->setSpacing(2);
	auto* headerLayout = new QHBoxLayout();
	headerLayout->setContentsMargins(0, 0, 0, 0);
	headerLayout->setSpacing(6);
	headerColumn->addLayout(headerLayout);

	BuildHeader(headerLayout);
	BuildTransferInfoRow(headerColumn);
	rootLayout->addWidget(headerWidget);

	// ── Body (collapsed by default) ─────────
	BuildBody();
	m_bodyBox->setVisible(false);
	rootLayout->addWidget(m_bodyBox);

	// ── Connect all change signals ───────────
	// Header widgets
	// Connected before OnAnyChanged so listeners of `changed` already see what the stage sets.
	connect(
		m_stageNameCombo,
		QOverload<int>::of(&QComboBox::currentIndexChanged),
		this,
		&TrainingStageRowWidget::ResolveStaticOpponentsCheck
	);
	connect(m_stageNameCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), this, &TrainingStageRowWidget::ResolveWarmStart);
	connect(m_stageNameCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
		m_trainOnGroup->SetStage(m_agentName, m_stageNameCombo->currentText());
	});
	connect(m_stageNameCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_trainOnGroup, &TrainOnGroup::OverridesChanged, this, &TrainingStageRowWidget::UpdateOverridesTag);
	connect(m_trainOnGroup, &TrainOnGroup::OverridesChanged, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_targetSpin, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
	        this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_targetSpin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) { UpdateTransferHint(); });

	// A target edited after a run is what the user now wants, so a progress reset keeps it.
	connect(m_targetSpin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) {
		if (!m_emittingChange && m_requestedSetup.has_value())
			m_requestedSetup->targetTotalTimesteps = ToStageSettings().targetTotalTimesteps;
	});

	// Bootstrap
	connect(m_bootstrapNewRadio,      &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_bootstrapLatestRadio,   &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_bootstrapLoadRadio,     &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_bootstrapContinueRadio, &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_sourceStageCombo,  QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_sourceVersionCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_branchContinueRadio, &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_branchSelectedRadio, &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_branchSelectedCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_branchCreateRadio, &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_newBranchEdit, &QLineEdit::textChanged, this, &TrainingStageRowWidget::OnAnyChanged);

	// Version
	connect(m_versionNoneRadio,    &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_versionMinorRadio,   &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_versionMajorRadio,   &QRadioButton::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_overrideVersionCheck, &QCheckBox::toggled,   this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_overrideMajorSpin, QOverload<int>::of(&QSpinBox::valueChanged),
	        this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_overrideMinorSpin, QOverload<int>::of(&QSpinBox::valueChanged),
	        this, &TrainingStageRowWidget::OnAnyChanged);
	m_notesDebounceTimer = new QTimer(this);
	m_notesDebounceTimer->setSingleShot(true);
	m_notesDebounceTimer->setInterval(400);
	connect(m_notesDebounceTimer, &QTimer::timeout, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_versionNotesEdit, &QTextEdit::textChanged,
	        this, [this]() { m_notesDebounceTimer->start(); });

	// Connected before OnAnyChanged so a listener of `changed` already sees the warm start as set by hand.
	connect(m_warmStartCheck, &QCheckBox::toggled, this, [this] {
		if (!m_showingWarmStart)
			m_warmStartCheckSetByHand = true;
	});
	connect(m_warmStartIterSpin, QOverload<int>::of(&QSpinBox::valueChanged), this, [this] {
		if (!m_showingWarmStart)
			m_warmStartIterationsSetByHand = true;
	});
	connect(m_warmStartCheck,      &QCheckBox::toggled, this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_warmStartIterSpin, QOverload<int>::of(&QSpinBox::valueChanged),
	        this, &TrainingStageRowWidget::OnAnyChanged);
	connect(m_keepRunIdCheck,        &QCheckBox::toggled, this, &TrainingStageRowWidget::OnAnyChanged);

	// Connected before OnAnyChanged so a listener of `changed` already sees the box as set by hand.
	connect(m_staticOpponentsCheck, &QCheckBox::toggled, this, [this](bool) {
		if (!m_resolvingStaticOpponents)
			m_staticOpponentsSetByHand = true;
	});
	connect(m_staticOpponentsCheck,  &QCheckBox::toggled, this, &TrainingStageRowWidget::OnAnyChanged);

	connect(m_startsNewChainCheck, &QCheckBox::toggled, this, [this](bool checked) {
		// A row that rejoins its chain grows from the previous segment, so a start it picked earlier must not stay pinned.
		if (!checked && !m_isFirstStage)
			m_bootstrapNewRadio->setChecked(true);

		UpdateBootstrapVisibility();
		if (IsChainStart() && m_bootstrapLoadRadio->isChecked())
			RefreshVersionsForStage(m_sourceVersionCombo, m_sourceStageCombo->currentText());
		UpdateBranchControls();
		UpdateVersionGroupVisibility();
		UpdateVersionLabel();
	});
	connect(m_startsNewChainCheck, &QCheckBox::toggled, this, &TrainingStageRowWidget::OnAnyChanged);

	// Bootstrap radio buttons also control sub-widget visibility, and refresh the version
	// dropdowns when their owning mode is selected (so the list stays in sync with disk).
	auto updateBootstrapSubWidgets = [this]() {
		bool loadMode = m_bootstrapLoadRadio->isChecked();
		bool latestMode = m_bootstrapLatestRadio->isChecked();
		m_sourceStageCombo->setVisible(loadMode);
		m_sourceVersionCombo->setVisible(loadMode);
		m_sourceStageLabel->setVisible(loadMode);
		m_sourceVersionLabel->setVisible(loadMode);
		m_latestSegmentLabel->setVisible(latestMode);
		UpdateVersionGroupVisibility();
		if (latestMode)
			RefreshLatestSegment();
		if (loadMode) {
			RefreshVersionsForStage(m_sourceVersionCombo, m_sourceStageCombo->currentText());
		}
		UpdateBranchControls();
	};
	connect(m_bootstrapNewRadio,      &QRadioButton::toggled, this, updateBootstrapSubWidgets);
	connect(m_bootstrapContinueRadio, &QRadioButton::toggled, this, updateBootstrapSubWidgets);
	connect(m_bootstrapLatestRadio,   &QRadioButton::toggled, this, updateBootstrapSubWidgets);
	connect(m_bootstrapLoadRadio,     &QRadioButton::toggled, this, updateBootstrapSubWidgets);

	// A revision increment on a continued transfer would branch a new segment and restart the teacher's fade.
	auto matchTransferRevisionToStart = [this](bool checked) {
		if (!checked || !m_isTransfer || m_emittingChange)
			return;

		QRadioButton* revision = m_bootstrapNewRadio->isChecked() ? m_versionMinorRadio : m_versionNoneRadio;
		revision->setChecked(true);
	};
	connect(m_bootstrapNewRadio, &QRadioButton::toggled, this, matchTransferRevisionToStart);
	connect(m_bootstrapLatestRadio, &QRadioButton::toggled, this, matchTransferRevisionToStart);
	connect(m_bootstrapContinueRadio, &QRadioButton::toggled, this, matchTransferRevisionToStart);

	// Segment combo refresh: source stage combo is only a filter for LoadFromExisting mode.
	connect(m_sourceStageCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, [this](int) {
		if (m_bootstrapLoadRadio->isChecked())
			RefreshVersionsForStage(m_sourceVersionCombo, m_sourceStageCombo->currentText());
	});
	connect(m_sourceVersionCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, [this](int) { UpdateBranchControls(); });
	connect(m_branchCreateRadio, &QRadioButton::toggled, this, [this](bool checked) {
		m_newBranchEdit->setVisible(checked);
		UpdateBranchControls();
		UpdateVersionLabel();
	});
	connect(m_branchContinueRadio, &QRadioButton::toggled, this, [this](bool) { UpdateVersionLabel(); });
	connect(m_branchSelectedRadio, &QRadioButton::toggled, this, [this](bool) {
		UpdateBranchControls();
		UpdateVersionLabel();
	});
	connect(m_branchSelectedCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, [this](int) { UpdateVersionLabel(); });
	connect(m_newBranchEdit, &QLineEdit::textChanged, this, [this](const QString&) { UpdateVersionLabel(); });

	// Override version controls visibility; also grey out the increment radios when override is active
	connect(m_overrideVersionCheck, &QCheckBox::toggled, this, [this](bool checked) {
		m_overrideMajorSpin->setVisible(checked);
		m_overrideMinorSpin->setVisible(checked);
		m_versionNoneRadio->setEnabled(!checked);
		m_versionMinorRadio->setEnabled(!checked);
		m_versionMajorRadio->setEnabled(!checked);
	});
	m_overrideMajorSpin->setVisible(false);
	m_overrideMinorSpin->setVisible(false);

	// Warm start iter visibility
	connect(m_warmStartCheck, &QCheckBox::toggled, this, [this](bool checked) {
		m_warmStartIterSpin->setVisible(checked);
	});
	m_warmStartIterSpin->setVisible(m_warmStartCheck->isChecked());

	// Version label: update whenever anything that affects the displayed version changes
	auto refreshVersionLabel = [this]() { UpdateVersionLabel(); };
	connect(m_bootstrapNewRadio,      &QRadioButton::toggled, this, refreshVersionLabel);
	connect(m_bootstrapContinueRadio, &QRadioButton::toggled, this, refreshVersionLabel);
	connect(m_bootstrapLatestRadio,   &QRadioButton::toggled, this, refreshVersionLabel);
	connect(m_bootstrapLoadRadio,     &QRadioButton::toggled, this, refreshVersionLabel);
	connect(m_sourceStageCombo,       QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, refreshVersionLabel);
	connect(m_sourceVersionCombo,     QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, refreshVersionLabel);
	connect(m_overrideVersionCheck,   &QCheckBox::toggled,    this, refreshVersionLabel);
	connect(m_overrideMajorSpin,      QOverload<int>::of(&QSpinBox::valueChanged),
	        this, refreshVersionLabel);
	connect(m_overrideMinorSpin,      QOverload<int>::of(&QSpinBox::valueChanged),
	        this, refreshVersionLabel);
	connect(m_versionNoneRadio,       &QRadioButton::toggled, this, refreshVersionLabel);
	connect(m_versionMinorRadio,      &QRadioButton::toggled, this, refreshVersionLabel);
	connect(m_versionMajorRadio,      &QRadioButton::toggled, this, refreshVersionLabel);
	connect(m_stageNameCombo,         QOverload<int>::of(&QComboBox::currentIndexChanged),
	        this, refreshVersionLabel);

	// Populate stage list
	RefreshAvailableStages();
	m_trainOnGroup->SetStage(m_agentName, m_stageNameCombo->currentText());
	UpdateOverridesTag();

	// Apply initial visibility for bootstrap sub-widgets
	updateBootstrapSubWidgets();
	UpdateBootstrapVisibility();
	UpdateKindVisibility();

	// Set initial version label text
	UpdateVersionLabel();

	// ── Bug fix: prevent accidental scroll-wheel edits ────────────────────
	// Install a filter that swallows wheel events unless the widget has focus
	// (i.e. the user explicitly clicked into it).  Also set StrongFocus so
	// the wheel itself cannot grant focus — the user must click first.
	auto* wheelFilter = new WheelEventFilter(this);
	auto installWheelFilter = [&](QWidget* w) {
		w->installEventFilter(wheelFilter);
		w->setFocusPolicy(Qt::StrongFocus);
	};
	installWheelFilter(m_stageNameCombo);
	installWheelFilter(m_targetSpin);
	installWheelFilter(m_existingVersionCombo);
	installWheelFilter(m_sourceStageCombo);
	installWheelFilter(m_sourceVersionCombo);
	installWheelFilter(m_branchSelectedCombo);
	installWheelFilter(m_overrideMajorSpin);
	installWheelFilter(m_overrideMinorSpin);
	installWheelFilter(m_warmStartIterSpin);
}

// ─────────────────────────────────────────────
// BuildHeader
// ─────────────────────────────────────────────

void TrainingStageRowWidget::BuildHeader(QHBoxLayout* layout)
{
	m_transferBadge = new QLabel("TRANSFER", this);
	m_transferBadge->setObjectName("transferBadge");
	m_transferBadge->setToolTip("Distills a teacher into this agent, then hands control to the student");
	layout->addWidget(m_transferBadge);

	m_stagePrefixLabel = new QLabel("Segment 1:", this);
	layout->addWidget(m_stagePrefixLabel);

	m_stageNameCombo = new QComboBox(this);
	m_stageNameCombo->setMinimumWidth(StageNameComboMinWidth);

	// It asks only for its minimum and takes what's left over, so the labels beside it aren't shortened while it has room to spare.
	m_stageNameCombo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);

	// Its height follows the row's, so it lines up with the overrides tag and the target.
	m_stageNameCombo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
	layout->addWidget(m_stageNameCombo);

	m_overridesTag = new ElidedLabel(this);
	m_overridesTag->setObjectName("overridesTag");
	m_overridesTag->setAlignment(Qt::AlignCenter);
	layout->addWidget(m_overridesTag);

	layout->addWidget(new QLabel("→", this));

	m_targetSpin = new TimestepSpinBox(this);
	m_targetSpin->setObjectName("targetTimestepsSpin");
	m_targetSpin->setRange(0.0, 1e7); // up to 10 trillion timesteps (stored in millions)
	m_targetSpin->setDecimals(6);

	// Size for the widest expected text ("999.99M", or "No limit" on a transfer row) + spin arrows + frame
	const int targetTextWidth =
		std::max(m_targetSpin->fontMetrics().horizontalAdvance("999.99M"), m_targetSpin->fontMetrics().horizontalAdvance("No limit"));
	m_targetSpin->setMinimumWidth(targetTextWidth + TargetStepButtonSize * 2 + TargetStepButtonGap + TargetSpinExtraWidth);
	m_targetSpin->setSingleStep(1.0);
	m_targetSpin->setValue(1.0);
	m_targetSpin->setToolTip("Target total timesteps (e.g. 500M, 1.5B)");
	layout->addWidget(m_targetSpin);

	m_currentTimestepsLabel = new QLabel("Cur: \xe2\x80\x94", this);  // "Cur: —"
	m_currentTimestepsLabel->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
	m_currentTimestepsLabel->setMinimumWidth(fontMetrics().horizontalAdvance(CurrentTimestepsWidthProbe) + LiveProgressColumnPad);
	m_currentTimestepsLabel->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
	layout->addWidget(m_currentTimestepsLabel);

	m_etaLabel = new QLabel("", this);
	m_etaLabel->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
	m_etaLabel->setMinimumWidth(fontMetrics().horizontalAdvance(EtaWidthProbe) + LiveProgressColumnPad);
	m_etaLabel->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
	layout->addWidget(m_etaLabel);

	auto* versionLabel = new ElidedLabel(this);
	versionLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
	versionLabel->setToolTip("Segment that will be created or used when this queue entry runs");

	// The segment's ID comes last.
	versionLabel->SetElideMode(Qt::ElideMiddle);
	versionLabel->SetPreferredWidth(fontMetrics().horizontalAdvance(VersionWidthProbe) + VersionColumnPad);
	versionLabel->setSizePolicy(QSizePolicy::Maximum, QSizePolicy::Preferred);
	m_versionLabel = versionLabel;
	layout->addWidget(m_versionLabel);

	m_expandButton = new QToolButton(this);
	m_expandButton->setObjectName("rowSettingsButton");
	m_expandButton->setIcon(style()->standardIcon(QStyle::SP_FileDialogDetailedView));
	m_expandButton->setFixedSize(RowActionButtonSize, RowActionButtonSize);
	m_expandButton->setIconSize(QSize(14, 14));
	m_expandButton->setCheckable(true);
	m_expandButton->setChecked(false);
	m_expandButton->setToolTip("Show / hide segment settings");
	connect(m_expandButton, &QToolButton::clicked, this, &TrainingStageRowWidget::OnExpandToggled);
	layout->addWidget(m_expandButton);

	m_upButton = new QPushButton(this);
	m_upButton->setObjectName("rowMoveUpButton");
	m_upButton->setIcon(MakeChevronIcon(true));
	m_upButton->setIconSize(QSize(16, 16));
	m_upButton->setFixedSize(RowActionButtonSize, RowActionButtonSize);
	m_upButton->setToolTip("Move up");
	connect(m_upButton, &QPushButton::clicked, this, &TrainingStageRowWidget::moveUpRequested);
	layout->addWidget(m_upButton);

	m_downButton = new QPushButton(this);
	m_downButton->setObjectName("rowMoveDownButton");
	m_downButton->setIcon(MakeChevronIcon(false));
	m_downButton->setIconSize(QSize(16, 16));
	m_downButton->setFixedSize(RowActionButtonSize, RowActionButtonSize);
	m_downButton->setToolTip("Move down");
	connect(m_downButton, &QPushButton::clicked, this, &TrainingStageRowWidget::moveDownRequested);
	layout->addWidget(m_downButton);

	m_deleteButton = new QPushButton("X", this);
	m_deleteButton->setObjectName("rowDeleteButton");
	m_deleteButton->setFixedSize(RowActionButtonSize, RowActionButtonSize);
	m_deleteButton->setToolTip("Remove segment");
	connect(m_deleteButton, &QPushButton::clicked, this, &TrainingStageRowWidget::deleteRequested);
	layout->addWidget(m_deleteButton);
}

void TrainingStageRowWidget::BuildTransferInfoRow(QVBoxLayout* column) {
	m_transferInfoRow = new QWidget(this);
	auto* layout = new QHBoxLayout(m_transferInfoRow);
	layout->setContentsMargins(0, 0, 0, 0);
	layout->setSpacing(0);

	m_teacherSummaryLabel = new QLabel(m_transferInfoRow);
	m_teacherSummaryLabel->setObjectName("transferTeacherSummary");
	m_teacherSummaryLabel->setProperty(ForgeGUI::TextRoleProperty, "muted");
	layout->addWidget(m_teacherSummaryLabel);

	m_transferHintLabel = new QLabel(m_transferInfoRow);
	m_transferHintLabel->setObjectName("transferTargetHint");
	m_transferHintLabel->setProperty(ForgeGUI::TextRoleProperty, "muted");
	layout->addWidget(m_transferHintLabel);
	layout->addStretch();

	column->addWidget(m_transferInfoRow);
	m_transferInfoRow->hide();
	m_targetSpin->installEventFilter(this);
}

// ─────────────────────────────────────────────
// BuildBody
// ─────────────────────────────────────────────

void TrainingStageRowWidget::BuildBody()
{
	m_bodyBox = new QGroupBox(this);
	m_bodyBox->setObjectName("stageOptionsGroup");
	auto* bodyLayout = new QVBoxLayout(m_bodyBox);

	// ── Teacher group (transfer rows only; first in the body) ──
	m_teacherGroup = new QGroupBox("Teacher", m_bodyBox);
	m_teacherGroup->setObjectName("stageTeacherGroup");
	auto* teacherGroupLayout = new QVBoxLayout(m_teacherGroup);
	m_teacherForm = new QWidget(m_teacherGroup);
	auto* teacherLayout = new QFormLayout(m_teacherForm);
	teacherLayout->setContentsMargins(0, 0, 0, 0);
	m_teacherAgent = new QComboBox(m_teacherForm);
	for (const std::string& name : AgentRegistry::GetAvailableAgents())
		m_teacherAgent->addItem(QString::fromStdString(name));
	m_teacherBuild = new QComboBox(m_teacherForm);
	m_teacherSegment = new QComboBox(m_teacherForm);
	m_teacherBuild->setPlaceholderText(tr("No builds available"));
	m_teacherSegment->setPlaceholderText(tr("No saved segments"));
	teacherLayout->addRow("Teacher agent", m_teacherAgent);
	teacherLayout->addRow("Teacher build", m_teacherBuild);
	teacherLayout->addRow("Teacher segment", m_teacherSegment);
	teacherGroupLayout->addWidget(m_teacherForm);
	m_teacherForm->hide();
	m_teacherGroup->hide();
	bodyLayout->addWidget(m_teacherGroup);

	// ── Team sizes, game mode and other overrides ──
	m_trainOnGroup = new TrainOnGroup(m_bodyBox);
	bodyLayout->addWidget(m_trainOnGroup);

	m_startsNewChainCheck = new QCheckBox("Start fresh here", m_bodyBox);
	m_startsNewChainCheck->setObjectName("startsNewChainCheck");
	m_startsNewChainCheck->setToolTip("Start a new chain at this segment instead of training on from the previous segment");
	bodyLayout->addWidget(m_startsNewChainCheck);

	// ── Bootstrap group (chain starts only) ──
	m_bootstrapGroup = new QGroupBox("Bootstrap Segment From...", m_bodyBox);
	m_bootstrapGroup->setObjectName("stageBootstrapGroup");
	auto* bootstrapLayout = new QVBoxLayout(m_bootstrapGroup);

	m_bootstrapNewRadio      = new QRadioButton("New (start from scratch)", m_bootstrapGroup);
	m_bootstrapLatestRadio   = new QRadioButton("Continue Latest Segment", m_bootstrapGroup);
	m_bootstrapContinueRadio = new QRadioButton(m_bootstrapGroup);
	m_bootstrapContinueRadio->setVisible(false);
	m_bootstrapLoadRadio     = new QRadioButton("Load From Existing Segment", m_bootstrapGroup);
	m_bootstrapNewRadio->setChecked(true);

	bootstrapLayout->addWidget(m_bootstrapNewRadio);
	bootstrapLayout->addWidget(m_bootstrapContinueRadio);
	bootstrapLayout->addWidget(m_bootstrapLatestRadio);
	m_latestSegmentLabel = new QLabel("Latest: none", m_bootstrapGroup);
	m_latestSegmentLabel->setProperty(ForgeGUI::TextRoleProperty, "muted");
	bootstrapLayout->addWidget(m_latestSegmentLabel);

	m_existingVersionCombo = new QComboBox(m_bootstrapGroup);
	m_existingVersionCombo->setVisible(false);

	bootstrapLayout->addWidget(m_bootstrapLoadRadio);

	auto* sourceRow = new QGridLayout();
	sourceRow->setContentsMargins(0, 0, 0, 0);
	sourceRow->setHorizontalSpacing(8);
	m_sourceStageCombo   = new QComboBox(m_bootstrapGroup);
	m_sourceVersionCombo = new QComboBox(m_bootstrapGroup);
	m_sourceStageCombo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
	m_sourceVersionCombo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
	m_sourceStageCombo->setVisible(false);
	m_sourceVersionCombo->setVisible(false);
	m_sourceStageLabel   = new QLabel("Training Stage:", m_bootstrapGroup);
	m_sourceVersionLabel = new QLabel("Segment:", m_bootstrapGroup);
	m_sourceStageLabel->setVisible(false);
	m_sourceVersionLabel->setVisible(false);
	sourceRow->addWidget(m_sourceVersionLabel, 0, 0);
	sourceRow->addWidget(m_sourceVersionCombo, 0, 1);
	sourceRow->addWidget(m_sourceStageLabel, 0, 2);
	sourceRow->addWidget(m_sourceStageCombo, 0, 3);
	sourceRow->setColumnStretch(1, 1);
	sourceRow->setColumnStretch(3, 1);
	bootstrapLayout->addLayout(sourceRow);

	bodyLayout->addWidget(m_bootstrapGroup);

	// ── Subsequent stage info label ──────────
	m_subsequentInfoLabel = new QLabel(m_bodyBox);
	m_subsequentInfoLabel->setText("<i>Bootstraps from the previous segment.</i>");
	m_subsequentInfoLabel->setTextFormat(Qt::RichText);
	bodyLayout->addWidget(m_subsequentInfoLabel);

	// ── Segment revision section ─────────────
	m_versionGroup = new QGroupBox("Segment Branch and Revision", m_bodyBox);
	m_versionGroup->setObjectName("stageVersionGroup");
	auto* versionGroup = m_versionGroup;
	auto* versionLayout = new QFormLayout(versionGroup);

	m_branchOptionsWidget = new QWidget(versionGroup);
	auto* branchLayout = new QHBoxLayout(m_branchOptionsWidget);
	branchLayout->setContentsMargins(0, 0, 0, 0);
	m_branchContinueRadio = new QRadioButton("Continue branch (main)", m_branchOptionsWidget);
	m_branchSelectedRadio = new QRadioButton("Continue existing branch", m_branchOptionsWidget);
	m_branchSelectedCombo = new QComboBox(m_branchOptionsWidget);
	m_branchSelectedCombo->addItem("main");
	m_branchCreateRadio = new QRadioButton("Create new branch", m_branchOptionsWidget);
	m_newBranchEdit = new QLineEdit(m_branchOptionsWidget);
	m_newBranchEdit->setPlaceholderText("Branch name");
	auto* branchButtonGroup = new QButtonGroup(m_branchOptionsWidget);
	branchButtonGroup->setExclusive(true);
	branchButtonGroup->addButton(m_branchContinueRadio);
	branchButtonGroup->addButton(m_branchSelectedRadio);
	branchButtonGroup->addButton(m_branchCreateRadio);
	branchLayout->addWidget(m_branchContinueRadio);
	branchLayout->addWidget(m_branchSelectedRadio);
	branchLayout->addWidget(m_branchSelectedCombo);
	branchLayout->addWidget(m_branchCreateRadio);
	branchLayout->addWidget(m_newBranchEdit);
	branchLayout->addStretch();
	m_branchContinueRadio->setChecked(true);
	m_branchSelectedCombo->setVisible(false);
	m_newBranchEdit->setVisible(false);
	versionLayout->addRow("Branch:", m_branchOptionsWidget);

	auto* versionIncrRow = new QHBoxLayout();
	m_versionNoneRadio = new QRadioButton("No Increment", versionGroup);
	m_versionMinorRadio = new QRadioButton("Next Minor", versionGroup);
	m_versionMajorRadio = new QRadioButton("Next Major", versionGroup);
	auto* revisionButtonGroup = new QButtonGroup(versionGroup);
	revisionButtonGroup->setExclusive(true);
	revisionButtonGroup->addButton(m_versionNoneRadio);
	revisionButtonGroup->addButton(m_versionMinorRadio);
	revisionButtonGroup->addButton(m_versionMajorRadio);
	m_versionMinorRadio->setChecked(true);
	versionIncrRow->addWidget(m_versionNoneRadio);
	versionIncrRow->addWidget(m_versionMinorRadio);
	versionIncrRow->addWidget(m_versionMajorRadio);
	versionIncrRow->addStretch();
	versionLayout->addRow("Revision:", versionIncrRow);

	auto* overrideRow = new QHBoxLayout();
	m_overrideVersionCheck = new QCheckBox("Override", versionGroup);
	m_overrideMajorSpin = new QSpinBox(versionGroup);
	m_overrideMajorSpin->setRange(1, 99999);
	m_overrideMajorSpin->setPrefix("Major: ");
	m_overrideMinorSpin = new QSpinBox(versionGroup);
	m_overrideMinorSpin->setRange(0, 99999);
	m_overrideMinorSpin->setPrefix("Minor: ");
	overrideRow->addWidget(m_overrideVersionCheck);
	overrideRow->addWidget(m_overrideMajorSpin);
	overrideRow->addWidget(m_overrideMinorSpin);
	overrideRow->addStretch();
	versionLayout->addRow("Override Revision:", overrideRow);

	m_versionNotesEdit = new QTextEdit(versionGroup);
	m_versionNotesEdit->setFixedHeight(60);
	m_versionNotesEdit->setPlaceholderText("Optional notes for this segment...");
	versionLayout->addRow("Notes:", m_versionNotesEdit);

	bodyLayout->addWidget(versionGroup);

	// ── Warm start group ─────────────────────
	m_warmStartGroup = new QGroupBox("Warm Start", m_bodyBox);
	m_warmStartGroup->setObjectName("stageWarmStartGroup");
	auto* warmLayout = new QHBoxLayout(m_warmStartGroup);

	m_warmStartCheck = new QCheckBox("Enable warm start", m_warmStartGroup);
	m_warmStartCheck->setChecked(true);
	m_warmStartIterSpin = new QSpinBox(m_warmStartGroup);
	m_warmStartIterSpin->setRange(0, 10000);
	m_warmStartIterSpin->setValue(20);
	m_warmStartIterSpin->setPrefix("Iterations: ");

	warmLayout->addWidget(m_warmStartCheck);
	warmLayout->addWidget(m_warmStartIterSpin);
	warmLayout->addStretch();

	bodyLayout->addWidget(m_warmStartGroup);

	// ── Misc options ─────────────────────────
	m_runOptionsGroup = new QGroupBox("Run Options", m_bodyBox);
	m_runOptionsGroup->setObjectName("stageRunOptionsGroup");
	auto* optionsRow = new QHBoxLayout(m_runOptionsGroup);
	m_keepRunIdCheck = new QCheckBox("Keep Run ID", m_runOptionsGroup);
	m_staticOpponentsCheck = new QCheckBox("Static Opponents", m_runOptionsGroup);

	optionsRow->addWidget(m_keepRunIdCheck);
	optionsRow->addWidget(m_staticOpponentsCheck);
	optionsRow->addStretch();
	bodyLayout->addWidget(m_runOptionsGroup);

	connect(m_teacherAgent, &QComboBox::currentTextChanged, this, [this] {
		RefreshTeacherBuilds();
		UpdateTeacherSummary();
		OnAnyChanged();
	});
	connect(m_teacherBuild, &QComboBox::currentIndexChanged, this, [this] {
		RefreshTeacherSegments();
		UpdateTeacherSummary();
		OnAnyChanged();
	});
	connect(m_teacherSegment, &QComboBox::currentIndexChanged, this, [this] {
		UpdateTeacherSummary();
		OnAnyChanged();
	});
}

// ─────────────────────────────────────────────
// Slots
// ─────────────────────────────────────────────

void TrainingStageRowWidget::OnExpandToggled()
{
	bool expanded = m_expandButton->isChecked();
	m_bodyBox->setVisible(expanded);
}

void TrainingStageRowWidget::FlushPendingNotes() {
	if (!m_notesDebounceTimer->isActive())
		return;

	m_notesDebounceTimer->stop();
	OnAnyChanged();
}

void TrainingStageRowWidget::OnAnyChanged()
{
	if (m_emittingChange)
		return;
	emit changed();
}

// ─────────────────────────────────────────────
// Public setters
// ─────────────────────────────────────────────

void TrainingStageRowWidget::RefreshTeacherBuilds(const QString& savedCheckpoint)
{
	const QSignalBlocker blocker(m_teacherBuild);
	m_teacherBuild->clear();
	const auto agent = m_teacherAgent->currentText().toStdString();
	const QFileInfo saved(savedCheckpoint);
	const auto segmentRoot = std::filesystem::path(saved.absoluteFilePath().toStdString()).parent_path().parent_path();
	int savedBuild = -1;
	const auto registered = AgentRegistry::GetAvailableAgents();
	if (std::find(registered.begin(), registered.end(), agent) != registered.end()) {
		const auto modelsRoot = ResolveAgentModelsFolder(agent);
		for (const auto& build : ListAgentBuilds(agent)) {
			m_teacherBuild->addItem(QString::fromStdString(build.buildName));
			if (!savedCheckpoint.isEmpty() && QFileInfo(QString::fromStdString(
				BuildStorage(modelsRoot, build.buildName).SegmentsRoot().string())) ==
				QFileInfo(QString::fromStdString(segmentRoot.parent_path().string())))
				savedBuild = m_teacherBuild->count() - 1;
		}
	}
	if (!savedCheckpoint.isEmpty() && savedBuild < 0) {
		m_teacherBuild->addItem(tr("Saved source"), savedCheckpoint);
		savedBuild = m_teacherBuild->count() - 1;
	}
	m_teacherBuild->setCurrentIndex(savedBuild >= 0 ? savedBuild : 0);
	RefreshTeacherSegments();
	if (savedCheckpoint.isEmpty())
		return;

	const QSignalBlocker segmentBlocker(m_teacherSegment);
	for (int i = 0; i < m_teacherSegment->count(); ++i) {
		if (QFileInfo(m_teacherSegment->itemData(i).toString()) == saved) {
			m_teacherSegment->setItemData(i, savedCheckpoint);
			m_teacherSegment->setCurrentIndex(i);
			return;
		}
	}
	// Keep older pinned weights and external teachers selectable when reopening a saved queue.
	m_teacherSegment->addItem(tr("%1 — saved at %2").arg(QString::fromStdString(segmentRoot.filename().string()), saved.fileName()), savedCheckpoint);
	m_teacherSegment->setCurrentIndex(m_teacherSegment->count() - 1);
	m_teacherSegment->setItemData(m_teacherSegment->currentIndex(), savedCheckpoint, Qt::ToolTipRole);
}

void TrainingStageRowWidget::RefreshTeacherSegments()
{
	const QSignalBlocker blocker(m_teacherSegment);
	m_teacherSegment->clear();
	if (m_teacherBuild->currentIndex() < 0)
		return;
	if (m_teacherBuild->currentData().isValid()) {
		const QString path = m_teacherBuild->currentData().toString();
		m_teacherSegment->addItem(tr("Saved checkpoint — %1").arg(QFileInfo(path).fileName()), path);
		m_teacherSegment->setItemData(0, path, Qt::ToolTipRole);
		m_teacherSegment->setCurrentIndex(0);
		return;
	}
	BuildStorage storage(ResolveAgentModelsFolder(m_teacherAgent->currentText().toStdString()),
		m_teacherBuild->currentText().toStdString());
	const auto segments = storage.ListSegments();
	for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
		if (it->checkpoints.empty())
			continue;
		const auto& checkpoint = it->checkpoints.back();
		m_teacherSegment->addItem(QString("%1 — %2 — %3")
			.arg(QString::fromStdString(it->segmentId), QString::fromStdString(it->stageName))
			.arg(checkpoint.timesteps), QString::fromStdString(storage.ResolveBuildPath(checkpoint.path).string()));
	}
	m_teacherSegment->setCurrentIndex(0);
}

void TrainingStageRowWidget::SetAgentName(const QString& agentName)
{
	m_agentName = agentName;
	RefreshAvailableStages();
	m_trainOnGroup->SetStage(m_agentName, m_stageNameCombo->currentText());
	ResolveStaticOpponentsCheck();
	ResolveWarmStart();
	RefreshLatestSegment();
	// Refresh version combos now that we know which agent's registry to query.
	if (IsChainStart()) {
		if (m_bootstrapLoadRadio->isChecked())
			RefreshVersionsForStage(m_sourceVersionCombo, m_sourceStageCombo->currentText());
	}
	UpdateVersionLabel();
}

void TrainingStageRowWidget::SetBuildName(const QString& buildName)
{
	m_buildName = buildName.trimmed();
	RefreshLatestSegment();
	if (IsChainStart()) {
		if (m_bootstrapLoadRadio && m_bootstrapLoadRadio->isChecked())
			RefreshVersionsForStage(m_sourceVersionCombo, m_sourceStageCombo->currentText());
	}
	UpdateVersionLabel();
}

void TrainingStageRowWidget::SetPlannedAction(const std::optional<QueuePlanEntry>& plannedAction)
{
	m_plannedAction = plannedAction;
	m_completionPreviewText.clear();
	UpdateVersionGroupVisibility();
	UpdateVersionLabel();
}

void TrainingStageRowWidget::SetDefaultBranchName(const QString& branchName)
{
	const QString normalized = NormalizeBranchName(branchName);
	if (m_continueBranchName == normalized)
		return;

	m_continueBranchName = normalized;
	UpdateBranchControls();
	UpdateVersionLabel();
}

void TrainingStageRowWidget::SetAvailableBranchNames(const QStringList& branchNames)
{
	if (!m_branchSelectedCombo)
		return;

	QStringList normalized;
	AddUniqueBranchName(normalized, "main");
	AddUniqueBranchName(normalized, m_continueBranchName);
	AddUniqueBranchName(normalized, m_latestSegmentBranchName);
	AddUniqueBranchName(normalized, m_newBranchEdit ? m_newBranchEdit->text() : QString());
	for (const QString& branchName : branchNames)
		AddUniqueBranchName(normalized, branchName);

	normalized.sort(Qt::CaseInsensitive);

	const QString previous = CurrentSelectedBranchName();
	QSignalBlocker blocker(m_branchSelectedCombo);
	m_branchSelectedCombo->clear();
	for (const QString& branchName : normalized)
		m_branchSelectedCombo->addItem(branchName);

	int index = m_branchSelectedCombo->findText(previous);
	if (index < 0)
		index = m_branchSelectedCombo->findText(m_continueBranchName);
	if (index < 0)
		index = m_branchSelectedCombo->findText("main");
	m_branchSelectedCombo->setCurrentIndex(std::max(0, index));
	UpdateBranchControls();
}

void TrainingStageRowWidget::SetIsFirstStage(bool first)
{
	m_isFirstStage = first;

	// The first entry is always a chain start and its toggle is hidden, so a stale checked flag would be saved invisibly.
	if (first) {
		QSignalBlocker blocker(m_startsNewChainCheck);
		m_startsNewChainCheck->setChecked(false);
	}

	UpdateBootstrapVisibility();

	// Re-apply version group / keepRunId visibility now that m_isFirstStage is correct.
	// (FromStageSettings runs before SetIsFirstStage, so its visibility call was stale.)
	UpdateVersionGroupVisibility();

	if (IsChainStart()) {
		if (m_bootstrapLoadRadio->isChecked())
			RefreshVersionsForStage(m_sourceVersionCombo, m_sourceStageCombo->currentText());
	}
	UpdateBranchControls();
	UpdateVersionLabel();
}

void TrainingStageRowWidget::SetStageNumberPrefixVisible(bool visible)
{
	m_stagePrefixVisible = visible;
	UpdateStagePrefix();
}

void TrainingStageRowWidget::SetStageNumber(int number)
{
	m_segmentNumber = std::max(1, number);
	UpdateStagePrefix();
}

void TrainingStageRowWidget::SetReadOnly(bool readOnly)
{
	m_stageNameCombo->setEnabled(!readOnly);
	m_targetSpin->setEnabled(!readOnly);
	m_trainOnGroup->SetReadOnly(readOnly);

	m_startsNewChainCheck->setEnabled(!readOnly);
	m_bootstrapNewRadio->setEnabled(!readOnly);
	m_bootstrapLatestRadio->setEnabled(!readOnly);
	m_bootstrapContinueRadio->setEnabled(!readOnly);
	m_bootstrapLoadRadio->setEnabled(!readOnly);
	m_existingVersionCombo->setEnabled(!readOnly);
	m_sourceStageCombo->setEnabled(!readOnly);
	m_sourceVersionCombo->setEnabled(!readOnly);
	m_branchContinueRadio->setEnabled(!readOnly);
	m_branchSelectedRadio->setEnabled(!readOnly);
	m_branchSelectedCombo->setEnabled(!readOnly);
	m_branchCreateRadio->setEnabled(!readOnly);
	m_newBranchEdit->setEnabled(!readOnly);

	const bool overrideChecked = m_overrideVersionCheck && m_overrideVersionCheck->isChecked();
	m_versionNoneRadio->setEnabled(!readOnly && !overrideChecked);
	m_versionMinorRadio->setEnabled(!readOnly && !overrideChecked);
	m_versionMajorRadio->setEnabled(!readOnly && !overrideChecked);
	m_overrideVersionCheck->setEnabled(!readOnly);
	m_overrideMajorSpin->setEnabled(!readOnly);
	m_overrideMinorSpin->setEnabled(!readOnly);
	m_versionNotesEdit->setEnabled(!readOnly);

	m_warmStartCheck->setEnabled(!readOnly);
	m_warmStartIterSpin->setEnabled(!readOnly);
	m_teacherForm->setEnabled(!readOnly);
	m_keepRunIdCheck->setEnabled(!readOnly);
	m_staticOpponentsCheck->setEnabled(!readOnly);

	m_upButton->setEnabled(!readOnly);
	m_downButton->setEnabled(!readOnly);
	m_deleteButton->setEnabled(!readOnly);
}

void TrainingStageRowWidget::SetActive(bool active)
{
	m_active = active;
	if (active) {
		m_completionPreviewText.clear();
		m_currentTimestepsLabel->setText("Cur: -");
		m_etaLabel->clear();
		UpdateVersionLabel();
	}
	RefreshColorMode();
}

void TrainingStageRowWidget::SetInvalid(bool invalid) {
	if (m_invalid == invalid)
		return;

	m_invalid = invalid;
	RefreshColorMode();
}

void TrainingStageRowWidget::RefreshColorMode()
{
	if (!m_active) {
		// Qt draws a plain widget's border only with this attribute, which would also give valid rows the theme's box.
		setAttribute(Qt::WA_StyledBackground, m_invalid);

		// The selector names the row, so the outline doesn't repeat around every label inside it.
		// It stays red with colors off, because it reports an error.
		const char* invalidStyle = "TrainingStageRowWidget { background: transparent; border: 1px solid #ff7d7d; border-radius: 4px; }";
		setStyleSheet(m_invalid ? invalidStyle : "");
		return;
	}

	const QString activeStyle =
		"TrainingStageRowWidget { background-color: #1d2223; border: 1px solid #62c6cc; border-radius: 4px; }";
	setStyleSheet(ForgeGUI::ApplyColorPreference(activeStyle, ForgeGUI::ApplicationColorsEnabled()));
}

void TrainingStageRowWidget::ClearCreatedIds()
{
	if (m_requestedSetup.has_value()) {
		StageSettings settings = ToStageSettings();
		RestoreRequestedSetup(settings);
		settings.createdSegmentId.clear();
		FromStageSettings(settings);
	} else if (m_isTransfer) {
		// The row offers its recorded segment only while it has one.
		m_existingVersionCombo->clear();
		if (m_bootstrapContinueRadio->isChecked())
			m_bootstrapNewRadio->setChecked(true);

		UpdateBootstrapVisibility();
	}

	m_createdSegmentId.clear();
	UpdateVersionGroupVisibility();
	UpdateVersionLabel();
}

namespace {
	// The width probes are measured before the theme's font applies, so the text can come out wider than the probe.
	void KeepLabelFullyVisible(QLabel* label) {
		label->setMinimumWidth(std::max(label->minimumWidth(), label->sizeHint().width()));
	}
}

void TrainingStageRowWidget::UpdateLiveTotalTimesteps(quint64 currentTotal)
{
	m_currentTimestepsLabel->setText(QString("Cur: %1").arg(ForgeGUI::FormatTimesteps(currentTotal)));
	KeepLabelFullyVisible(m_currentTimestepsLabel);
}

void TrainingStageRowWidget::UpdateEtaText(const QString& etaText)
{
	m_etaLabel->setText(etaText);
	KeepLabelFullyVisible(m_etaLabel);
}

void TrainingStageRowWidget::MarkCompleted(const QString& versionId)
{
	const QString completedVersion = versionId.trimmed();
	m_currentTimestepsLabel->setText("Cur: -");
	m_etaLabel->clear();
	m_completionPreviewText = completedVersion.isEmpty()
		? QString("Completed")
		: QString("%1 Completed").arg(completedVersion);
	UpdateVersionLabel();
	SetActive(false);
}

// ─────────────────────────────────────────────
// Serialization
// ─────────────────────────────────────────────

StageSettings TrainingStageRowWidget::ToStageSettings() const
{
	StageSettings s;

	s.stageName             = m_stageNameCombo->currentText().toStdString();
	s.targetTotalTimesteps  = std::llround(m_targetSpin->value() * 1'000'000.0);

	s.parameterOverrides = m_trainOnGroup->Overrides();

	// Bootstrap
	BootstrapConfig bc;
	if (m_bootstrapContinueRadio->isChecked()) {
		bc.mode = BootstrapConfig::Mode::ContinueExisting;
		bc.selectedExistingVersionId = CurrentComboId(m_existingVersionCombo).toStdString();
	} else if (m_bootstrapLatestRadio->isChecked()) {
		bc.mode = BootstrapConfig::Mode::ContinueLatest;
		bc.selectedExistingVersionId = m_latestSegmentId.toStdString();
	} else if (m_bootstrapLoadRadio->isChecked()) {
		bc.mode = BootstrapConfig::Mode::LoadFromOtherStage;
		bc.sourceStage     = CurrentComboStage(m_sourceVersionCombo).toStdString();
		bc.sourceVersionId = CurrentComboId(m_sourceVersionCombo).toStdString();
	} else {
		bc.mode = BootstrapConfig::Mode::New;
	}

	if (m_branchCreateRadio->isChecked()) {
		bc.branchMode = BootstrapConfig::BranchMode::CreateNew;
		s.branchName = m_newBranchEdit->text().trimmed().toStdString();
	} else if (m_branchSelectedRadio->isChecked()) {
		bc.branchMode = BootstrapConfig::BranchMode::ContinueSelected;
		s.branchName = CurrentSelectedBranchName().toStdString();
	} else {
		bc.branchMode = BootstrapConfig::BranchMode::ContinueExisting;
		s.branchName = CurrentContinueBranchName().toStdString();
	}
	s.bootstrap = bc;

	// Version increment
	if (m_versionMajorRadio->isChecked())
		s.versionIncrement = VersionIncrement::Major;
	else if (m_versionMinorRadio->isChecked())
		s.versionIncrement = VersionIncrement::Minor;
	else
		s.versionIncrement = VersionIncrement::None;

	// Version override
	if (m_overrideVersionCheck->isChecked()) {
		RocketForge::SegmentVersionNumber vn;
		vn.major = m_overrideMajorSpin->value();
		vn.minor = m_overrideMinorSpin->value();
		s.versionOverride = vn;
	}

	s.versionNotes = m_versionNotesEdit->toPlainText().toStdString();

	if (m_warmStartCheckSetByHand)
		s.warmStartPolicy = m_warmStartCheck->isChecked();
	if (m_warmStartIterationsSetByHand)
		s.warmStartIterations = m_warmStartIterSpin->value();

	if (m_isTransfer) {
		s.transfer = m_transferSettings.value_or(TransferSettings{});
		s.transfer->teacherAgent = m_teacherAgent->currentText().toStdString();
		s.transfer->teacherCheckpoint = m_teacherSegment->currentData().toString().toStdString();
	}

	s.keepRunId              = m_keepRunIdCheck->isChecked();
	if (m_staticOpponentsSetByHand)
		s.staticOpponentsEnabled = m_staticOpponentsCheck->isChecked();

	s.createdSegmentId = m_createdSegmentId.toStdString();
	s.requestedSetup   = m_requestedSetup;
	s.startsNewChain   = m_startsNewChainCheck->isChecked();

	return s;
}

void TrainingStageRowWidget::FromStageSettings(const StageSettings& s)
{
	m_emittingChange = true;

	// Stage name
	{
		const QString stageName = QString::fromStdString(s.stageName);
		int idx = m_stageNameCombo->findText(stageName);

		if (idx < 0 && !stageName.isEmpty()) {
			idx = m_stageNameCombo->count();
			m_stageNameCombo->addItem(stageName);
			m_stageNameCombo->setItemData(idx, true, UnknownStageRole);
		}

		if (idx >= 0)
			m_stageNameCombo->setCurrentIndex(idx);
	}

	m_trainOnGroup->SetOverrides(s.parameterOverrides);
	UpdateOverridesTag();

	// Bootstrap
	RefreshContinuableSegment(s);
	switch (s.bootstrap.mode) {
	case BootstrapConfig::Mode::ContinueLatest:
		m_bootstrapLatestRadio->setChecked(true);
		RefreshLatestSegment();
		break;
	case BootstrapConfig::Mode::ContinueExisting:
		if (s.transfer) {
			const bool hasSegment = m_existingVersionCombo->count() > 0;
			(hasSegment ? m_bootstrapContinueRadio : m_bootstrapNewRadio)->setChecked(true);
		} else {
			m_bootstrapLoadRadio->setChecked(true);
			const int allStagesIndex = m_sourceStageCombo->findText(AllStagesLabel);
			if (allStagesIndex >= 0)
				m_sourceStageCombo->setCurrentIndex(allStagesIndex);
			RefreshVersionsForStage(m_sourceVersionCombo, m_sourceStageCombo->currentText());
			SelectSavedSegment(
				m_sourceVersionCombo,
				QString::fromStdString(s.bootstrap.selectedExistingVersionId),
				QString::fromStdString(s.stageName),
				QString::fromStdString(s.branchName)
			);
		}
		break;
	case BootstrapConfig::Mode::LoadFromOtherStage:
		m_bootstrapLoadRadio->setChecked(true);
		{
			QString stage = QString::fromStdString(s.bootstrap.sourceStage.empty()
				? std::string(AllStagesLabel)
				: s.bootstrap.sourceStage);
			int idx = m_sourceStageCombo->findText(stage);
			if (idx >= 0)
				m_sourceStageCombo->setCurrentIndex(idx);
			else {
				const int allStagesIndex = m_sourceStageCombo->findText(AllStagesLabel);
				if (allStagesIndex >= 0)
					m_sourceStageCombo->setCurrentIndex(allStagesIndex);
			}

			RefreshVersionsForStage(m_sourceVersionCombo, m_sourceStageCombo->currentText());
			SelectSavedSegment(
				m_sourceVersionCombo,
				QString::fromStdString(s.bootstrap.sourceVersionId),
				QString::fromStdString(s.bootstrap.sourceStage),
				QString::fromStdString(s.branchName)
			);
		}
		break;
	case BootstrapConfig::Mode::New:
	default:
		m_bootstrapNewRadio->setChecked(true);
		break;
	}

	if (s.bootstrap.branchMode == BootstrapConfig::BranchMode::CreateNew) {
		m_branchCreateRadio->setChecked(true);
		m_newBranchEdit->setText(QString::fromStdString(s.branchName.empty() ? std::string("main") : s.branchName));
		m_newBranchEdit->setVisible(true);
	} else if (s.bootstrap.branchMode == BootstrapConfig::BranchMode::ContinueSelected) {
		m_branchSelectedRadio->setChecked(true);
		SetAvailableBranchNames(QStringList{ QString::fromStdString(s.branchName.empty() ? std::string("main") : s.branchName) });
		const int index = m_branchSelectedCombo->findText(QString::fromStdString(s.branchName.empty() ? std::string("main") : s.branchName));
		if (index >= 0)
			m_branchSelectedCombo->setCurrentIndex(index);
		m_branchSelectedCombo->setVisible(true);
		m_newBranchEdit->setVisible(false);
	} else {
		m_continueBranchName = QString::fromStdString(s.branchName.empty() ? std::string("main") : s.branchName);
		m_branchContinueRadio->setChecked(true);
		m_branchSelectedCombo->setVisible(false);
		m_newBranchEdit->setVisible(false);
	}
	UpdateBranchControls();

	// Segment revision increment. "none", the default, means continuing a segment;
	// a stage with no segment to continue creates one, so it shows the next minor revision.
	VersionIncrement displayedIncrement = s.versionIncrement;
	const bool hasCreatedSegment = !s.createdSegmentId.empty();
	const bool continuesExisting =
		((s.bootstrap.mode == BootstrapConfig::Mode::ContinueExisting ||
		  s.bootstrap.mode == BootstrapConfig::Mode::ContinueLatest) &&
		 (!s.bootstrap.selectedExistingVersionId.empty() || hasCreatedSegment)) ||
		(s.bootstrap.mode == BootstrapConfig::Mode::LoadFromOtherStage &&
		 !s.bootstrap.sourceVersionId.empty());
	if (displayedIncrement == VersionIncrement::None && !hasCreatedSegment && !continuesExisting)
		displayedIncrement = VersionIncrement::Minor;

	if (displayedIncrement == VersionIncrement::Major)
		m_versionMajorRadio->setChecked(true);
	else if (displayedIncrement == VersionIncrement::Minor)
		m_versionMinorRadio->setChecked(true);
	else
		m_versionNoneRadio->setChecked(true);

	// Version override
	if (s.versionOverride.has_value()) {
		m_overrideVersionCheck->setChecked(true);
		m_overrideMajorSpin->setValue(s.versionOverride->major);
		m_overrideMinorSpin->setValue(s.versionOverride->minor);
		m_overrideMajorSpin->setVisible(true);
		m_overrideMinorSpin->setVisible(true);
		m_versionNoneRadio->setEnabled(false);
		m_versionMinorRadio->setEnabled(false);
		m_versionMajorRadio->setEnabled(false);
	} else {
		m_overrideVersionCheck->setChecked(false);
		m_overrideMajorSpin->setVisible(false);
		m_overrideMinorSpin->setVisible(false);
		m_versionNoneRadio->setEnabled(true);
		m_versionMinorRadio->setEnabled(true);
		m_versionMajorRadio->setEnabled(true);
	}

	m_versionNotesEdit->setPlainText(QString::fromStdString(s.versionNotes));
	m_notesDebounceTimer->stop(); // loading isn't an edit

	m_warmStartCheckSetByHand = s.warmStartPolicy.has_value();
	m_warmStartIterationsSetByHand = s.warmStartIterations.has_value();
	ShowWarmStart(s.warmStartPolicy, s.warmStartIterations);

	m_transferSettings = s.transfer;
	m_isTransfer = s.transfer.has_value();
	UpdateKindVisibility();
	m_targetSpin->setValue(s.transfer && s.EffectiveTarget() == UINT64_MAX
		? 0.0 : static_cast<double>(s.targetTotalTimesteps) / 1'000'000.0);

	// Without this the field stays scrolled from the previous text, which clips the first letter of "No limit".
	m_targetSpin->findChild<QLineEdit*>()->setCursorPosition(0);
	{
		const QSignalBlocker blocker(m_teacherAgent);
		const QString teacher = s.transfer ? QString::fromStdString(s.transfer->teacherAgent) : m_agentName;
		if (s.transfer && m_teacherAgent->findText(teacher) < 0)
			m_teacherAgent->addItem(teacher);
		m_teacherAgent->setCurrentText(teacher);
	}
	if (s.transfer)
		RefreshTeacherBuilds(QString::fromStdString(s.transfer->teacherCheckpoint));
	else {
		const QSignalBlocker blocker(m_teacherBuild);
		m_teacherBuild->clear();
		m_teacherSegment->clear();
	}
	m_keepRunIdCheck->setChecked(s.keepRunId);

	m_staticOpponentsSetByHand = s.staticOpponentsEnabled.has_value();

	if (m_staticOpponentsSetByHand) {
		m_resolvingStaticOpponents = true;
		m_staticOpponentsCheck->setChecked(*s.staticOpponentsEnabled);
		m_resolvingStaticOpponents = false;
	} else {
		ResolveStaticOpponentsCheck();
	}

	m_createdSegmentId = QString::fromStdString(s.createdSegmentId);
	m_requestedSetup   = s.requestedSetup;
	m_startsNewChainCheck->setChecked(s.startsNewChain);
	UpdateTeacherSummary();
	UpdateTransferHint();

	m_emittingChange = false;

	// Sync sub-widget visibility for bootstrap mode
	{
		bool loadMode     = m_bootstrapLoadRadio->isChecked();
		bool latestMode   = m_bootstrapLatestRadio->isChecked();
		m_sourceStageCombo->setVisible(loadMode);
		m_sourceVersionCombo->setVisible(loadMode);
		m_sourceStageLabel->setVisible(loadMode);
		m_sourceVersionLabel->setVisible(loadMode);
		m_latestSegmentLabel->setVisible(latestMode);
		UpdateVersionGroupVisibility();
		UpdateBranchControls();
	}

	UpdateVersionLabel();
}

// ─────────────────────────────────────────────
// Private helpers
// ─────────────────────────────────────────────

void TrainingStageRowWidget::UpdateVersionGroupVisibility()
{
	// Hide version settings and Keep Run ID only when this row is locked to the segment it created earlier.
	// A chain start keeps the controls visible so Override can create a new revision from its selected segment.
	const bool willContinue = !IsChainStart() &&
		!m_createdSegmentId.isEmpty() &&
		m_plannedAction.has_value() &&
		m_plannedAction->kind != ActionKind::StartNew &&
		m_plannedAction->segmentId == m_createdSegmentId.toStdString();

	if (m_versionGroup)   m_versionGroup->setVisible(!willContinue);
	if (m_keepRunIdCheck) m_keepRunIdCheck->setVisible(!willContinue);
}

void TrainingStageRowWidget::ResolveStaticOpponentsCheck() {
	if (m_staticOpponentsSetByHand)
		return;

	m_resolvingStaticOpponents = true;
	m_staticOpponentsCheck->setChecked(RocketForgeTraining::StageTrainsAgainstStaticOpponents(
		m_agentName.toStdString(),
		m_stageNameCombo->currentText().toStdString(),
		std::nullopt
	));
	m_resolvingStaticOpponents = false;
}

void TrainingStageRowWidget::ResolveWarmStart() {
	ShowWarmStart(
		m_warmStartCheckSetByHand ? std::optional(m_warmStartCheck->isChecked()) : std::nullopt,
		m_warmStartIterationsSetByHand ? std::optional(m_warmStartIterSpin->value()) : std::nullopt
	);
}

void TrainingStageRowWidget::ShowWarmStart(const std::optional<bool>& enabled, const std::optional<int>& iterations) {
	const RocketForge::WarmStartConfig stage =
		RocketForgeTraining::StageWarmStart(m_agentName.toStdString(), m_stageNameCombo->currentText().toStdString());

	m_showingWarmStart = true;
	m_warmStartCheck->setChecked(enabled.value_or(stage.enabled));
	m_warmStartIterSpin->setValue(iterations.value_or(stage.iterations));
	m_warmStartIterSpin->setVisible(m_warmStartCheck->isChecked());
	m_showingWarmStart = false;
}

void TrainingStageRowWidget::RefreshAvailableStages()
{
	// Repopulate stage combo from registry
	std::vector<std::string> stages;
	if (!m_agentName.isEmpty()) {
		auto agent = AgentRegistry::Create(m_agentName.toStdString());
		stages = RocketForge::StageRegistry::GetCompatibleStages(*agent);
	} else {
		stages = RocketForge::StageRegistry::GetAvailableStages();
	}
	{
		QSignalBlocker blocker(m_stageNameCombo);
		QString current = m_stageNameCombo->currentText();
		m_stageNameCombo->clear();
		for (const auto& name : stages)
			m_stageNameCombo->addItem(QString::fromStdString(name));
		if (!current.isEmpty()) {
			int idx = m_stageNameCombo->findText(current);
			if (idx >= 0)
				m_stageNameCombo->setCurrentIndex(idx);
			else if (m_stageNameCombo->count() > 0)
				m_stageNameCombo->setCurrentIndex(0);
		}
	}

	// Repopulate source stage combo (for bootstrap LoadFromOtherStage)
	{
		QSignalBlocker blocker(m_sourceStageCombo);
		QString current = m_sourceStageCombo->currentText();
		m_sourceStageCombo->clear();
		m_sourceStageCombo->addItem(AllStagesLabel);
		for (const auto& name : stages)
			m_sourceStageCombo->addItem(QString::fromStdString(name));
		if (!current.isEmpty()) {
			int idx = m_sourceStageCombo->findText(current);
			if (idx >= 0)
				m_sourceStageCombo->setCurrentIndex(idx);
			else if (m_sourceStageCombo->count() > 0)
				m_sourceStageCombo->setCurrentIndex(0);
		} else if (m_sourceStageCombo->count() > 0) {
			m_sourceStageCombo->setCurrentIndex(0);
		}
	}
}

void TrainingStageRowWidget::RefreshLatestSegment()
{
	m_latestSegmentId.clear();
	m_latestSegmentBranchName = "main";

	if (!m_latestSegmentLabel)
		return;

	if (m_agentName.isEmpty() || m_buildName.isEmpty()) {
		if (m_bootstrapLatestRadio)
			m_bootstrapLatestRadio->setText("Continue Latest Segment (none)");
		m_latestSegmentLabel->setText("Latest: none");
		UpdateBranchControls();
		return;
	}

	std::optional<RocketForge::SegmentVersionSummary> latest =
		RocketForgeTraining::LatestBuildVersion(m_agentName.toStdString(), m_buildName.toStdString());
	if (!latest.has_value()) {
		if (m_bootstrapLatestRadio)
			m_bootstrapLatestRadio->setText("Continue Latest Segment (none)");
		m_latestSegmentLabel->setText("Latest: none");
		UpdateBranchControls();
		return;
	}

	m_latestSegmentId = QString::fromStdString(latest->id);
	m_latestSegmentBranchName = QString::fromStdString(latest->branchName.empty() ? std::string("main") : latest->branchName);
	if (m_bootstrapLatestRadio)
		m_bootstrapLatestRadio->setText(QString("Continue Latest Segment (%1)").arg(m_latestSegmentId));
	m_latestSegmentLabel->setText(
		QString("Latest: %1 - Branch: %2")
			.arg(SegmentDisplayLabel(latest.value()))
			.arg(m_latestSegmentBranchName));
	UpdateBranchControls();
}

void TrainingStageRowWidget::RefreshContinuableSegment(const StageSettings& settings) {
	m_existingVersionCombo->clear();

	const std::string& selectedId = settings.bootstrap.selectedExistingVersionId;
	const bool continuesSelected = settings.bootstrap.mode == BootstrapConfig::Mode::ContinueExisting && !selectedId.empty();
	const std::string& segmentId = continuesSelected ? selectedId : settings.createdSegmentId;

	if (!settings.transfer || segmentId.empty())
		return;

	const QString id = QString::fromStdString(segmentId);
	RefreshVersionsForStage(m_existingVersionCombo, AllStagesLabel);

	SelectSavedSegment(m_existingVersionCombo, id, QString::fromStdString(settings.stageName), QString::fromStdString(settings.branchName));
	m_bootstrapContinueRadio->setText(tr("Continue This Segment (%1)").arg(id));
}

bool TrainingStageRowWidget::IsTransfer() const {
	return m_isTransfer;
}

bool TrainingStageRowWidget::HasKnownStage() const {
	return !m_stageNameCombo->currentData(UnknownStageRole).toBool();
}

bool TrainingStageRowWidget::IsChainStart() const
{
	return m_isFirstStage || m_isTransfer || (m_startsNewChainCheck && m_startsNewChainCheck->isChecked());
}

void TrainingStageRowWidget::UpdateBootstrapVisibility()
{
	if (!m_bootstrapGroup || !m_subsequentInfoLabel || !m_startsNewChainCheck)
		return;

	const bool chainStart = IsChainStart();

	// A transfer row is always the chain start, so it has no start-fresh choice.
	m_startsNewChainCheck->setVisible(!m_isFirstStage && !m_isTransfer);
	m_bootstrapGroup->setVisible(chainStart);
	m_subsequentInfoLabel->setVisible(!chainStart);

	// Validation lets only the first entry continue the latest segment.
	m_bootstrapLatestRadio->setVisible(m_isFirstStage);
	if (chainStart && !m_isFirstStage && m_bootstrapLatestRadio->isChecked())
		m_bootstrapNewRadio->setChecked(true);

	// A transfer row starts New, continues its own segment, or continues the latest; loading another segment is not offered.
	m_bootstrapContinueRadio->setVisible(m_isTransfer && m_existingVersionCombo->count() > 0);
	m_bootstrapLoadRadio->setVisible(!m_isTransfer);
	if (m_isTransfer && m_bootstrapLoadRadio->isChecked())
		m_bootstrapNewRadio->setChecked(true);
}

void TrainingStageRowWidget::UpdateKindVisibility() {
	UpdateStageComboMinimum();
	m_transferBadge->setVisible(m_isTransfer);
	m_transferInfoRow->setVisible(m_isTransfer);
	m_teacherGroup->setVisible(m_isTransfer);
	m_teacherForm->setVisible(m_isTransfer);
	m_warmStartGroup->setVisible(!m_isTransfer);
	m_runOptionsGroup->setVisible(!m_isTransfer);
	m_upButton->setVisible(!m_isTransfer);
	m_downButton->setVisible(!m_isTransfer);

	// A transfer target of 0 runs until stopped, which the spin box shows as "No limit".
	m_targetSpin->setSpecialValueText(m_isTransfer ? tr("No limit") : QString());
	m_targetSpin->setToolTip(
		m_isTransfer ? tr("Total timesteps at which the queue advances. Enter 0 to run until stopped.")
					 : tr("Target total timesteps (e.g. 500M, 1.5B)")
	);

	if (m_isTransfer && !m_emittingChange && m_teacherBuild->count() == 0)
		RefreshTeacherBuilds();

	UpdateBootstrapVisibility();
	UpdateStagePrefix();
	UpdateTeacherSummary();
	UpdateTransferHint();
}

void TrainingStageRowWidget::UpdateStageComboMinimum() {
	// The transfer badge, the "Student plays in:" prefix and the overrides tag take room
	// the live progress labels need at the minimum window width.
	// The combo elides its text, so it can give that room up.
	const bool crowded = m_isTransfer || !m_overridesTag->text().isEmpty();
	m_stageNameCombo->setMinimumWidth(crowded ? CrowdedStageNameComboMinWidth : StageNameComboMinWidth);
}

void TrainingStageRowWidget::UpdateTransferHint() {
	const QString hint =
		m_isTransfer ? ForgeGUI::TransferTargetHint(static_cast<quint64>(std::llround(m_targetSpin->value() * 1'000'000.0))) : QString();
	m_transferHintLabel->setText(hint);
	m_transferHintLabel->setVisible(!hint.isEmpty());
}

void TrainingStageRowWidget::UpdateTeacherSummary() {
	QStringList parts;

	for (const QString& part : {m_teacherAgent->currentText(), m_teacherBuild->currentText(), m_teacherSegment->currentText()}) {
		if (!part.isEmpty())
			parts << part;
	}

	const QString summary = tr("teacher: %1").arg(parts.join(" / "));
	m_teacherSummaryText = summary;
	m_teacherSummaryLabel->setToolTip(summary);
	m_teacherSummaryLabel->setVisible(m_isTransfer);
	UpdateTransferInfoLayout();
}

bool TrainingStageRowWidget::eventFilter(QObject* watched, QEvent* event) {
	if (watched == m_targetSpin && (event->type() == QEvent::Move || event->type() == QEvent::Resize))
		UpdateTransferInfoLayout();

	return QWidget::eventFilter(watched, event);
}

void TrainingStageRowWidget::UpdateTransferInfoLayout() {
	if (!m_transferInfoRow || !m_teacherSummaryLabel)
		return;

	// The hint starts at the target's left edge, so the teacher summary gets the room to its left, elided when it does not fit.
	const QPoint targetInHeader = m_targetSpin->mapTo(m_transferInfoRow->parentWidget(), QPoint(0, 0));
	const int summaryWidth = std::max(0, targetInHeader.x() - m_transferInfoRow->x());
	m_teacherSummaryLabel->setFixedWidth(summaryWidth);
	m_teacherSummaryLabel->setText(
		m_teacherSummaryLabel->fontMetrics().elidedText(m_teacherSummaryText, Qt::ElideRight, std::max(0, summaryWidth - TeacherSummaryGap))
	);
}

void TrainingStageRowWidget::UpdateStagePrefix() {
	// The stage of a transfer row is the one the student plays in while the teacher guides it.
	m_stagePrefixLabel->setText(m_isTransfer ? tr("Student plays in:") : QString("Segment %1:").arg(m_segmentNumber));
	m_stagePrefixLabel->setVisible(m_stagePrefixVisible || m_isTransfer);
}

void TrainingStageRowWidget::UpdateOverridesTag() {
	const QString summary = m_trainOnGroup->Summary();
	m_overridesTag->setText(summary);
	m_overridesTag->setToolTip(tr("Overrides this segment's training stage: %1").arg(summary));
	m_overridesTag->setVisible(!summary.isEmpty());
	UpdateStageComboMinimum();
}

void TrainingStageRowWidget::UpdateBranchControls()
{
	if (!m_branchContinueRadio || !m_branchSelectedCombo || !m_newBranchEdit)
		return;

	const QString branchName = CurrentContinueBranchName();
	m_branchContinueRadio->setText(QString("Continue branch (%1)").arg(branchName));
	m_branchSelectedCombo->setVisible(m_branchSelectedRadio && m_branchSelectedRadio->isChecked());
	m_newBranchEdit->setVisible(m_branchCreateRadio && m_branchCreateRadio->isChecked());
	if (m_newBranchEdit->text().trimmed().isEmpty())
		m_newBranchEdit->setPlaceholderText(branchName == "main" ? "new-branch" : branchName + "-2");
}

void TrainingStageRowWidget::RefreshVersionsForStage(QComboBox* targetCombo, const QString& stageName)
{
	QSignalBlocker blocker(targetCombo);
	const QString prevSelection = CurrentComboId(targetCombo);
	const QString prevStage = CurrentComboStage(targetCombo);
	const QString prevBranch = CurrentComboBranch(targetCombo);
	targetCombo->clear();
	if (m_agentName.isEmpty() || m_buildName.isEmpty())
		return;

	const std::string stageFilter = stageName == AllStagesLabel
		? std::string()
		: stageName.toStdString();
	auto versions = RocketForgeTraining::ListBuildVersions(
		m_agentName.toStdString(),
		m_buildName.toStdString(),
		stageFilter,
		false);
	std::sort(
		versions.begin(),
		versions.end(),
		[](const RocketForge::SegmentVersionSummary& a, const RocketForge::SegmentVersionSummary& b) {
			if (a.major != b.major)
				return a.major > b.major;
			if (a.minor != b.minor)
				return a.minor > b.minor;
			return a.id > b.id;
		}

	);
	for (const auto& v : versions) {
		targetCombo->addItem(SegmentDisplayLabel(v), QString::fromStdString(v.id));
		targetCombo->setItemData(targetCombo->count() - 1, QString::fromStdString(v.stageName), SegmentStageRole);
		targetCombo->setItemData(targetCombo->count() - 1, QString::fromStdString(v.branchName.empty() ? std::string("main") : v.branchName), SegmentBranchRole);
	}
	if (!prevSelection.isEmpty()) {
		const bool filteredOut = !stageFilter.empty() && prevStage != stageName;

		if (!filteredOut)
			SelectSavedSegment(targetCombo, prevSelection, prevStage, prevBranch);
	}

	UpdateBranchControls();
}

void TrainingStageRowWidget::SelectSavedSegment(
	QComboBox* combo,
	const QString& segmentId,
	const QString& stageName,
	const QString& branchName
) {
	if (segmentId.isEmpty())
		return;

	int index = combo->findData(segmentId);

	if (index < 0) {
		// Without a build there is nothing to be missing from yet.
		const bool missing = !m_buildName.isEmpty() && !SegmentExists(m_agentName, m_buildName, segmentId);
		index = combo->count();
		combo->addItem(missing ? segmentId + " (missing)" : segmentId, segmentId);
		combo->setItemData(index, stageName, SegmentStageRole);
		combo->setItemData(index, branchName, SegmentBranchRole);
	}

	combo->setCurrentIndex(index);
}

QString TrainingStageRowWidget::CurrentComboId(const QComboBox* combo) const
{
	if (!combo)
		return {};

	const QString id = combo->currentData().toString().trimmed();
	return id.isEmpty() ? combo->currentText().trimmed() : id;
}

QString TrainingStageRowWidget::CurrentComboStage(const QComboBox* combo) const
{
	if (!combo)
		return {};

	return combo->currentData(SegmentStageRole).toString().trimmed();
}

QString TrainingStageRowWidget::CurrentComboBranch(const QComboBox* combo) const
{
	if (!combo)
		return "main";

	const QString branch = combo->currentData(SegmentBranchRole).toString().trimmed();
	return branch.isEmpty() ? QString("main") : branch;
}

QString TrainingStageRowWidget::CurrentContinueBranchName() const
{
	if (IsChainStart()) {
		if (m_bootstrapLatestRadio && m_bootstrapLatestRadio->isChecked()) {
			const QString branch = m_latestSegmentBranchName.trimmed();
			return branch.isEmpty() ? QString("main") : branch;
		}

		if (m_bootstrapLoadRadio && m_bootstrapLoadRadio->isChecked())
			return CurrentComboBranch(m_sourceVersionCombo);

		if (m_bootstrapContinueRadio && m_bootstrapContinueRadio->isChecked())
			return CurrentComboBranch(m_existingVersionCombo);
	}

	const QString branch = m_continueBranchName.trimmed();
	return branch.isEmpty() ? QString("main") : branch;
}

QString TrainingStageRowWidget::CurrentSelectedBranchName() const
{
	if (!m_branchSelectedCombo)
		return "main";

	return NormalizeBranchName(m_branchSelectedCombo->currentText());
}

void TrainingStageRowWidget::UpdateVersionLabel()
{
	if (!m_versionLabel)
		return;

	if (m_buildName.trimmed().isEmpty()) {
		SetVersionPreviewText("Set build first");
		return;
	}

	if (!m_completionPreviewText.isEmpty()) {
		SetVersionPreviewText(m_completionPreviewText);
		return;
	}

	if (!HasKnownStage()) {
		SetVersionPreviewText("Unknown training stage");
		return;
	}

	if (!m_plannedAction.has_value()) {
		SetVersionPreviewText(QString());
		return;
	}

	if (!m_plannedAction->missingSegmentId.empty()) {
		SetVersionPreviewText(QString("Missing segment: %1").arg(QString::fromStdString(m_plannedAction->missingSegmentId)));
		return;
	}

	if (!m_plannedAction->missingCheckpointsSegmentId.empty()) {
		const QString missingId = QString::fromStdString(m_plannedAction->missingCheckpointsSegmentId);
		SetVersionPreviewText(QString("Not on this PC: %1").arg(missingId));
		return;
	}

	const QString segmentId = QString::fromStdString(m_plannedAction->segmentId);
	const QString sourceSegmentId = QString::fromStdString(m_plannedAction->sourceSegmentId);

	switch (m_plannedAction->kind) {
	case ActionKind::Skip:
		SetVersionPreviewText(segmentId.isEmpty() ? QString("Completed") : QString("%1 Completed").arg(segmentId));
		break;
	case ActionKind::Continue:
		SetVersionPreviewText(QString("Will continue: %1").arg(segmentId));
		break;
	case ActionKind::StartNew:
		// A later entry always grows from the entry before it, so only a chain start's source says something new.
		if (IsChainStart() && !sourceSegmentId.isEmpty())
			SetVersionPreviewText(QString("From: %1 -> %2").arg(sourceSegmentId, segmentId));
		else
			SetVersionPreviewText(QString("Will create: %1").arg(segmentId));
		break;
	}
}

void TrainingStageRowWidget::SetVersionPreviewText(const QString& text)
{
	m_versionLabel->setText(text);
	m_versionLabel->setToolTip(text);
}
