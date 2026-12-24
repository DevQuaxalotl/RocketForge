#include "Logging/RunLogFile.h"

#include <algorithm>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

RocketForge::RunLogFile::RunLogFile(const std::filesystem::path& file) : _path(file) {
	std::error_code error;
	std::filesystem::create_directories(file.parent_path(), error);

	_stream.open(file, std::ios::app | std::ios::binary);

	if (!_stream)
		throw std::runtime_error("Cannot open the run log " + file.string());
}

void RocketForge::RunLogFile::Write(std::string_view text) {
	std::lock_guard lock(_mutex);

	_stream.write(text.data(), static_cast<std::streamsize>(text.size()));
	_stream.flush();
}

void RocketForge::RunLogFile::WriteWithoutWaiting(std::string_view text) noexcept {
	// If the lock is taken, write anyway: interleaved text beats a hung crash handler.
	const bool locked = _mutex.try_lock();

	try {
		_stream.write(text.data(), static_cast<std::streamsize>(text.size()));
		_stream.flush();
	} catch (...) {
	}

	if (locked)
		_mutex.unlock();
}

std::filesystem::path RocketForge::MakeRunLogPath(
	const std::filesystem::path& folder,
	const std::string& app,
	std::chrono::system_clock::time_point now,
	int processId
) {
	const std::time_t time = std::chrono::system_clock::to_time_t(now);
	std::tm local{};
#ifdef _WIN32
	localtime_s(&local, &time);
#else
	localtime_r(&time, &local);
#endif

	std::ostringstream name;
	name << "forge-" << app << '-' << std::put_time(&local, "%Y%m%d-%H%M%S") << '-' << processId << ".log";

	return folder / name.str();
}

void RocketForge::PruneRunLogs(
	const std::filesystem::path& folder,
	const std::string& app,
	size_t keep,
	const std::filesystem::path& current
) {
	const std::string prefix = "forge-" + app + "-";
	std::vector<std::filesystem::path> logs;

	std::error_code error;

	for (const auto& entry : std::filesystem::directory_iterator(folder, error)) {
		const std::string name = entry.path().filename().string();

		if (entry.is_regular_file(error) && name.starts_with(prefix) && name.ends_with(".log"))
			logs.push_back(entry.path());
	}

	std::sort(logs.begin(), logs.end(), [](const auto& a, const auto& b) { return a.filename() > b.filename(); });

	for (size_t index = keep; index < logs.size(); index++) {
		if (logs[index].filename() != current.filename())
			std::filesystem::remove(logs[index], error);
	}
}
