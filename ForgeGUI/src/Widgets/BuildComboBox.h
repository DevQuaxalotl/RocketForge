#pragma once

#include <QComboBox>
#include <QString>

/**
 * QComboBox listing the builds for a given agent (RocketForgeTraining::ListAgentBuilds).
 * Shows a placeholder ("N/A") when the agent has no builds,
 * and a requested build that no longer exists as "<name> (missing)", so nothing silently moves to another build.
 * Emits BuildChanged on user change.
 */
class BuildComboBox : public QComboBox
{
    Q_OBJECT
public:
    explicit BuildComboBox(QWidget* parent = nullptr);

    static constexpr const char* NoBuildLabel = "N/A";

    /** Set the agent whose builds are listed, then repopulate. */
    void SetAgent(const QString& agentName);

    /** Repopulate for the current agent, preferring `preferred` (or current) selection. */
    void Refresh(const QString& preferred = QString());

    /** Empty string when no real build is selected (i.e. placeholder showing). */
    QString CurrentBuildName() const;

    /** True when the selected build has no folder in the agent's Models folder. */
    bool IsCurrentBuildMissing() const;

    /** Selects the build without emitting BuildChanged, listing it as missing when the agent has builds but not this one. */
    void SetCurrentBuild(const QString& buildName);

signals:
    void BuildChanged(const QString& buildName);

protected:
    /** Ignored, so scrolling over the list never switches builds. */
    void wheelEvent(QWheelEvent* event) override;

private:
    /** Lists the agent's builds and selects the first; the caller blocks signals. */
    void ListBuilds();

    int FindBuild(const QString& buildName) const;

    QString m_agentName;
};
