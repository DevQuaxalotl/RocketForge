#pragma once

#include "RemoteSync/RemoteSyncCommand.h"

#include <QGroupBox>

#include <functional>

class QCheckBox;
class QLabel;
class QPushButton;
class TrainingDashboardTests;

namespace ForgeGUI
{
	class RemoteSyncRunner;

	/**
	 * Training-tab controls for the remote-training sync scripts (pull, push, training image).
	 * Emits RunningChanged(true) before a process starts and RunningChanged(false) before Finished,
	 * so a sync that fails to start still unlocks whatever RunningChanged(true) locked.
	 */
	class RemoteSyncPanel : public QGroupBox
	{
		Q_OBJECT

	public:
		explicit RemoteSyncPanel(const QString& repoRoot, QWidget* parent = nullptr);

		/** Whether the sync scripts can run here; they are Windows PowerShell scripts, so the panel is disabled elsewhere. */
		static constexpr bool IsSupported() {
#ifdef _WIN32
			return true;
#else
			return false;
#endif
		}

		void SetTarget(const QString& agent, const QString& build, const QString& preset);

		/** Which syncs may start; the owner derives these from the other runs in progress. */
		void SetAvailability(bool canPush, bool canPull);

		/**
		 * Saves pending UI edits before a sync reads the preset's settings file from disk.
		 * When it returns false the sync doesn't start, because the reload after it would drop the unsaved edits.
		 */
		void SetFlushSettings(std::function<bool()> flushSettings);

		bool IsRunning() const;
		void CancelAndWait();

	signals:
		void RunningChanged(bool running, ForgeGUI::RemoteSyncKind kind);
		void LineReceived(const QString& line);
		void Finished(ForgeGUI::RemoteSyncKind kind, ForgeGUI::RemoteSyncOutcome outcome, int exitCode);

	private:
		friend class ::TrainingDashboardTests;

		void OnPullClicked();
		void OnPushClicked();
		void OnPushImageClicked();
		void OnRunnerLine(const QString& line);
		void OnRunnerFinished(RemoteSyncKind kind, RemoteSyncOutcome outcome, int exitCode);
		bool FlushSettings();
		void StartSync(RemoteSyncKind kind, const QStringList& arguments);
		QString ScriptPath(RemoteSyncKind kind) const;
		void SetStatus(const QString& text, const QColor& color);
		void UpdateControls();

		QString m_repoRoot;
		QString m_agent;
		QString m_build;
		QString m_preset;
		std::function<bool()> m_flushSettings;
		bool m_canPush = false;
		bool m_canPull = false;

		RemoteSyncRunner* m_runner = nullptr;
		QPushButton* m_pullButton = nullptr;
		QPushButton* m_pushButton = nullptr;
		QCheckBox* m_allModelsCheck = nullptr;
		QCheckBox* m_tempCheckpointsCheck = nullptr;
		QCheckBox* m_allTempCheckpointsCheck = nullptr;
		QPushButton* m_pushImageButton = nullptr;
		QLabel* m_statusLabel = nullptr;
		QPushButton* m_cancelButton = nullptr;
	};
}
