#include "BuildComboBox.h"

#include <ForgeTraining.h>
#include <Storage/BuildStorage.h>

#include <QSignalBlocker>
#include <QWheelEvent>

#include <algorithm>

namespace {
    /** Each build's real name; the placeholder has none. */
    constexpr int BuildNameRole = Qt::UserRole;

    constexpr int MissingRole = Qt::UserRole + 1;
}

BuildComboBox::BuildComboBox(QWidget* parent) : QComboBox(parent)
{
    connect(this, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [this](int) { emit BuildChanged(CurrentBuildName()); });
}

void BuildComboBox::wheelEvent(QWheelEvent* event) {
    event->ignore();
}

void BuildComboBox::SetAgent(const QString& agentName)
{
    const QString newAgent = agentName.trimmed();

    if (newAgent == m_agentName) {
        Refresh();
        return;
    }

    // Another agent's build is only a guess here, so it's kept when this agent has one of that name and never shown as missing.
    const QString previousBuild = CurrentBuildName();
    m_agentName = newAgent;

    const QSignalBlocker blocker(this);
    ListBuilds();
    setCurrentIndex(std::max(0, FindBuild(previousBuild)));
}

void BuildComboBox::Refresh(const QString& preferred)
{
    const QString requested = preferred.trimmed().isEmpty() ? CurrentBuildName() : preferred.trimmed();

    const QSignalBlocker blocker(this);
    ListBuilds();
    SetCurrentBuild(requested);
}

void BuildComboBox::ListBuilds() {
    clear();

    for (const RocketForgeTraining::BuildSummary& build : RocketForgeTraining::ListAgentBuilds(m_agentName.toStdString())) {
        const QString name = QString::fromStdString(build.buildName);
        addItem(name, name);
    }

    if (count() == 0)
        addItem(NoBuildLabel);

    setCurrentIndex(0);
}

int BuildComboBox::FindBuild(const QString& buildName) const {
    return buildName.isEmpty() ? -1 : findData(buildName, BuildNameRole, Qt::MatchExactly | Qt::MatchCaseSensitive);
}

QString BuildComboBox::CurrentBuildName() const
{
    return currentData(BuildNameRole).toString();
}

bool BuildComboBox::IsCurrentBuildMissing() const {
    return currentData(MissingRole).toBool();
}

void BuildComboBox::SetCurrentBuild(const QString& buildName)
{
    const QString requested = buildName.trimmed();
    const bool hasBuilds = !itemData(0, BuildNameRole).toString().isEmpty();
    if (requested.isEmpty() || !hasBuilds)
        return;

    const QSignalBlocker blocker(this);
    int index = FindBuild(requested);

    if (index < 0) {
        addItem(requested + " (missing)", requested);
        index = count() - 1;
        setItemData(index, true, MissingRole);
        setItemData(index, "This agent has no build of this name. It may have been renamed, deleted, or not pulled yet.", Qt::ToolTipRole);
    }

    setCurrentIndex(index);
}
