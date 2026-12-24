#include "ChildProcess.h"

#include <cwchar>
#include <map>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#endif

namespace fs = std::filesystem;

namespace RocketForge {
	namespace {
		/** How often a running process is checked against its time limit and for a stop request. */
		constexpr std::chrono::milliseconds POLL_INTERVAL{100};

		constexpr size_t READ_BUFFER_BYTES = 4096;

		[[noreturn]] void ThrowSystemError(int code, const std::string& action) {
			throw std::runtime_error(action + ": " + std::system_category().message(code));
		}

		/** Decides when a process that's still running has to end. */
		class EndConditions {
		public:
			explicit EndConditions(const ChildProcessOptions& options) : _options(options), _start(std::chrono::steady_clock::now()) {}

			/** Why the process has to end now, or nothing while it may go on. */
			std::optional<ChildProcessEnd> Check() const {
				if (_options.stopRequested && _options.stopRequested())
					return ChildProcessEnd::Stopped;

				if (_options.timeLimit && std::chrono::steady_clock::now() - _start >= *_options.timeLimit)
					return ChildProcessEnd::TimedOut;

				return std::nullopt;
			}

		private:
			const ChildProcessOptions& _options;
			std::chrono::steady_clock::time_point _start;
		};

#ifdef _WIN32
		struct HandleCloser {
			void operator()(HANDLE handle) const { CloseHandle(handle); }
		};

		using UniqueHandle = std::unique_ptr<void, HandleCloser>;

		struct AttributeListDeleter {
			void operator()(LPPROC_THREAD_ATTRIBUTE_LIST list) const { DeleteProcThreadAttributeList(list); }
		};

		// Quotes one argument so CommandLineToArgvW and the MSVC runtime read it back unchanged.
		std::wstring QuoteArgument(const std::wstring& argument) {
			std::wstring quoted = L"\"";
			size_t backslashes = 0;

			for (wchar_t c : argument) {
				if (c == L'\\') {
					++backslashes;
					continue;
				}

				quoted.append(c == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
				backslashes = 0;
				quoted.push_back(c);
			}

			quoted.append(backslashes * 2, L'\\');
			quoted.push_back(L'"');
			return quoted;
		}

		std::wstring CommandLine(const ChildProcessOptions& options) {
			std::wstring commandLine = QuoteArgument(options.executable.wstring());
			for (const std::string& argument : options.arguments)
				commandLine += L" " + QuoteArgument(fs::path(argument).wstring());

			return commandLine;
		}

		struct IgnoreCaseLess {
			bool operator()(const std::wstring& a, const std::wstring& b) const { return _wcsicmp(a.c_str(), b.c_str()) < 0; }
		};

		/** This process's environment with the additions, as CreateProcessW's block of NUL-terminated "name=value" entries. */
		std::wstring EnvironmentBlock(const std::vector<std::pair<std::string, std::string>>& additions) {
			std::map<std::wstring, std::wstring, IgnoreCaseLess> variables;

			wchar_t* const current = GetEnvironmentStringsW();
			if (!current)
				throw std::runtime_error("Unable to read this process's environment.");

			for (const wchar_t* entry = current; *entry; entry += std::wcslen(entry) + 1) {
				const std::wstring text = entry;

				// The hidden per-drive folders are named like "=C:", so a name's first character is never the separator.
				const size_t separator = text.find(L'=', 1);
				if (separator != std::wstring::npos)
					variables[text.substr(0, separator)] = text.substr(separator + 1);
			}

			FreeEnvironmentStringsW(current);

			for (const auto& [name, value] : additions)
				variables[fs::path(name).wstring()] = fs::path(value).wstring();

			std::wstring block;
			for (const auto& [name, value] : variables)
				block += name + L"=" + value + L'\0';

			return block + L'\0';
		}

		/** A job whose processes all end when its last handle closes, which Windows does however this process ends. */
		UniqueHandle CreateKillOnCloseJob() {
			UniqueHandle job(CreateJobObjectW(nullptr, nullptr));
			JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
			limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

			if (!job || !SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
				ThrowSystemError((int)GetLastError(), "Unable to create a job for a child process");

			return job;
		}

		/** Starts the process inside the job, with outputHandle as its stdout and stderr and the only handle it inherits. */
		UniqueHandle StartProcess(const ChildProcessOptions& options, HANDLE job, HANDLE outputHandle) {
			constexpr DWORD ATTRIBUTE_COUNT = 1;
			SIZE_T attributeBytes = 0;
			InitializeProcThreadAttributeList(nullptr, ATTRIBUTE_COUNT, 0, &attributeBytes);
			std::vector<char> attributeBuffer(attributeBytes);
			const auto attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributeBuffer.data());
			if (!InitializeProcThreadAttributeList(attributes, ATTRIBUTE_COUNT, 0, &attributeBytes))
				ThrowSystemError((int)GetLastError(), "Unable to prepare a child process");

			const std::unique_ptr<std::remove_pointer_t<LPPROC_THREAD_ATTRIBUTE_LIST>, AttributeListDeleter> attributesOwner(attributes);
			if (!UpdateProcThreadAttribute(
					attributes,
					0,
					PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
					&outputHandle,
					sizeof(outputHandle),
					nullptr,
					nullptr
				))
				ThrowSystemError((int)GetLastError(), "Unable to limit a child process's handles");

			STARTUPINFOEXW startupInfo{};
			startupInfo.StartupInfo.cb = sizeof(startupInfo);
			startupInfo.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
			startupInfo.StartupInfo.hStdOutput = outputHandle;
			startupInfo.StartupInfo.hStdError = outputHandle;
			startupInfo.lpAttributeList = attributes;

			std::wstring commandLine = CommandLine(options);
			std::wstring environment = options.environment.empty() ? std::wstring() : EnvironmentBlock(options.environment);

			// Suspended, so it can't start a process of its own before it belongs to the job.
			const DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT;
			const BOOL inheritHandles = TRUE;
			PROCESS_INFORMATION processInfo{};
			const BOOL started = CreateProcessW(
				nullptr,
				commandLine.data(),
				nullptr,
				nullptr,
				inheritHandles,
				flags,
				environment.empty() ? nullptr : environment.data(),
				options.workingDirectory.wstring().c_str(),
				&startupInfo.StartupInfo,
				&processInfo
			);
			if (!started)
				ThrowSystemError((int)GetLastError(), "Unable to start " + options.executable.string());

			UniqueHandle process(processInfo.hProcess);
			const UniqueHandle mainThread(processInfo.hThread);

			if (!AssignProcessToJobObject(job, process.get())) {
				const int error = (int)GetLastError();
				TerminateProcess(process.get(), 1);
				ThrowSystemError(error, "Unable to tie " + options.executable.string() + " to this process");
			}

			ResumeThread(mainThread.get());
			return process;
		}

		void ReadAll(HANDLE pipe, std::string& output) {
			char buffer[READ_BUFFER_BYTES];
			DWORD bytesRead = 0;
			while (ReadFile(pipe, buffer, sizeof(buffer), &bytesRead, nullptr) && bytesRead > 0)
				output.append(buffer, bytesRead);
		}
#else
		class UniqueDescriptor {
		public:
			explicit UniqueDescriptor(int descriptor) : _descriptor(descriptor) {}

			~UniqueDescriptor() { Close(); }

			UniqueDescriptor(const UniqueDescriptor&) = delete;
			UniqueDescriptor& operator=(const UniqueDescriptor&) = delete;

			int Get() const { return _descriptor; }

			void Close() {
				if (_descriptor >= 0)
					close(_descriptor);

				_descriptor = -1;
			}

		private:
			int _descriptor;
		};

		struct Pipe {
			UniqueDescriptor readEnd;
			UniqueDescriptor writeEnd;
		};

		/** A pipe that no started program keeps open unless it's given one of the ends. */
		Pipe CreateClosingPipe() {
			int ends[2];
			if (pipe2(ends, O_CLOEXEC) != 0)
				ThrowSystemError(errno, "Unable to create a pipe for a child process");

			return {UniqueDescriptor(ends[0]), UniqueDescriptor(ends[1])};
		}

		std::vector<char*> NullTerminatedPointers(std::vector<std::string>& texts) {
			std::vector<char*> pointers;
			for (std::string& text : texts)
				pointers.push_back(text.data());

			pointers.push_back(nullptr);
			return pointers;
		}

		std::vector<std::string> EnvironmentEntries(const std::vector<std::pair<std::string, std::string>>& additions) {
			std::map<std::string, std::string> variables;

			for (char** entry = environ; *entry; entry++) {
				const std::string text = *entry;
				const size_t separator = text.find('=');
				if (separator != std::string::npos)
					variables[text.substr(0, separator)] = text.substr(separator + 1);
			}

			for (const auto& [name, value] : additions)
				variables[name] = value;

			std::vector<std::string> entries;
			for (const auto& [name, value] : variables)
				entries.push_back(name + "=" + value);

			return entries;
		}

		/** Everything the forked child needs, built before the fork. */
		struct ChildSetup {
			const char* executable;
			const char* workingDirectory;
			char* const* arguments;
			char* const* environment;
			pid_t parent;
			int output;

			/** Receives errno when the program can't be started, and closes unused when it can. */
			int failure;
		};

		// Runs between fork and exec, where only async-signal-safe calls are allowed:
		// another thread may have held a lock at the fork.
		[[noreturn]] void BecomeProgram(const ChildSetup& setup) {
			constexpr int FAILED_START = 127;

			// The signal only arrives for a parent that dies later, so one that's already gone is checked separately.
			const bool tiedToParent = setpgid(0, 0) == 0 && prctl(PR_SET_PDEATHSIG, SIGKILL) == 0;
			if (tiedToParent && getppid() != setup.parent)
				_exit(FAILED_START);

			const int input = open("/dev/null", O_RDONLY);
			const bool redirected = input >= 0 && dup2(input, STDIN_FILENO) >= 0 && dup2(setup.output, STDOUT_FILENO) >= 0 &&
				dup2(setup.output, STDERR_FILENO) >= 0;

			if (tiedToParent && redirected && chdir(setup.workingDirectory) == 0)
				execve(setup.executable, setup.arguments, setup.environment);

			const int error = errno;
			[[maybe_unused]] const ssize_t written = write(setup.failure, &error, sizeof(error));
			_exit(FAILED_START);
		}

		/** Starts the process as the leader of its own process group, with output as its stdout and stderr. */
		pid_t StartProcess(const ChildProcessOptions& options, int output) {
			std::vector<std::string> arguments = {options.executable.string()};
			arguments.insert(arguments.end(), options.arguments.begin(), options.arguments.end());
			std::vector<std::string> environment = EnvironmentEntries(options.environment);

			const std::string executable = options.executable.string();
			const std::string workingDirectory = options.workingDirectory.string();
			const std::vector<char*> argumentPointers = NullTerminatedPointers(arguments);
			const std::vector<char*> environmentPointers = NullTerminatedPointers(environment);

			Pipe failure = CreateClosingPipe();
			const ChildSetup setup = {
				.executable = executable.c_str(),
				.workingDirectory = workingDirectory.c_str(),
				.arguments = argumentPointers.data(),
				.environment = environmentPointers.data(),
				.parent = getpid(),
				.output = output,
				.failure = failure.writeEnd.Get(),
			};

			const pid_t child = fork();
			if (child < 0)
				ThrowSystemError(errno, "Unable to start " + executable);

			if (child == 0)
				BecomeProgram(setup);

			failure.writeEnd.Close();

			int error = 0;
			ssize_t bytesRead = 0;

			do {
				bytesRead = read(failure.readEnd.Get(), &error, sizeof(error));
			} while (bytesRead < 0 && errno == EINTR);

			if (bytesRead > 0) {
				waitpid(child, nullptr, 0);
				ThrowSystemError(error, "Unable to start " + executable);
			}

			return child;
		}

		/** Owns a started process: ends its group and reaps it, at the latest when destroyed. */
		class RunningChild {
		public:
			explicit RunningChild(pid_t id) : _id(id) {}

			~RunningChild() { End(); }

			RunningChild(const RunningChild&) = delete;
			RunningChild& operator=(const RunningChild&) = delete;

			bool HasExited() const {
				// Leaves the process unreaped, so its id still names its group when End runs.
				siginfo_t info{};
				return waitid(P_PID, _id, &info, WEXITED | WNOHANG | WNOWAIT) == 0 && info.si_pid == _id;
			}

			/** Ends whatever still runs in the group and returns the process's wait status. */
			int End() {
				if (_ended)
					return _status;

				kill(-_id, SIGKILL);

				while (waitpid(_id, &_status, 0) < 0 && errno == EINTR) {
				}

				_ended = true;
				return _status;
			}

		private:
			pid_t _id;
			bool _ended = false;
			int _status = 0;
		};

		enum class PipeState { Idle, Data, Closed };

		/** Appends one read's worth of output, waiting up to timeout for some to arrive. */
		PipeState ReadOnce(int descriptor, std::chrono::milliseconds timeout, std::string& output) {
			pollfd request = {.fd = descriptor, .events = POLLIN, .revents = 0};
			if (poll(&request, 1, (int)timeout.count()) <= 0)
				return PipeState::Idle;

			char buffer[READ_BUFFER_BYTES];
			const ssize_t bytesRead = read(descriptor, buffer, sizeof(buffer));
			if (bytesRead < 0 && errno == EINTR)
				return PipeState::Idle;

			if (bytesRead <= 0)
				return PipeState::Closed;

			output.append(buffer, (size_t)bytesRead);
			return PipeState::Data;
		}
#endif
	}

#ifdef _WIN32
	ChildProcessResult RunChildProcess(const ChildProcessOptions& options) {
		SECURITY_ATTRIBUTES inheritable{.nLength = sizeof(SECURITY_ATTRIBUTES), .bInheritHandle = TRUE};
		HANDLE readEnd = nullptr;
		HANDLE writeEnd = nullptr;
		if (!CreatePipe(&readEnd, &writeEnd, &inheritable, 0))
			ThrowSystemError((int)GetLastError(), "Unable to create a pipe for a child process");

		const UniqueHandle readPipe(readEnd);
		UniqueHandle writePipe(writeEnd);

		ChildProcessResult result;

		// Closing the job ends the process, which ends the reader's input, so the reader has to be destroyed after the job.
		std::jthread reader;
		const UniqueHandle job = CreateKillOnCloseJob();
		const UniqueHandle process = StartProcess(options, job.get(), writePipe.get());
		writePipe.reset();
		reader = std::jthread([&readPipe, &result] { ReadAll(readPipe.get(), result.output); });

		const EndConditions endConditions(options);
		std::optional<ChildProcessEnd> forcedEnd;
		while (!forcedEnd && WaitForSingleObject(process.get(), (DWORD)POLL_INTERVAL.count()) == WAIT_TIMEOUT)
			forcedEnd = endConditions.Check();

		DWORD exitCode = 0;
		GetExitCodeProcess(process.get(), &exitCode);
		result.exitCode = (int)exitCode;
		result.end = forcedEnd.value_or(ChildProcessEnd::Exited);

		// Anything the process left running would otherwise hold the pipe open.
		const UINT jobExitCode = 1;
		TerminateJobObject(job.get(), jobExitCode);
		reader.join();
		return result;
	}

	fs::path CurrentExecutablePath() {
		// The size limit of a path that Windows can return.
		constexpr size_t MAX_PATH_CHARACTERS = 32768;

		std::wstring path(MAX_PATH_CHARACTERS, L'\0');
		const DWORD length = GetModuleFileNameW(nullptr, path.data(), (DWORD)path.size());
		if (length == 0 || length >= path.size())
			throw std::runtime_error("Unable to find this program's own path.");

		path.resize(length);
		return path;
	}
#else
	ChildProcessResult RunChildProcess(const ChildProcessOptions& options) {
		/** The pipe closes slightly before the process can be seen to have exited. */
		constexpr std::chrono::milliseconds EXIT_POLL_INTERVAL{10};

		Pipe pipe = CreateClosingPipe();
		RunningChild child(StartProcess(options, pipe.writeEnd.Get()));
		pipe.writeEnd.Close();

		ChildProcessResult result;
		const EndConditions endConditions(options);
		std::optional<ChildProcessEnd> forcedEnd;
		PipeState pipeState = PipeState::Idle;

		while (!child.HasExited()) {
			forcedEnd = endConditions.Check();
			if (forcedEnd)
				break;

			if (pipeState == PipeState::Closed)
				std::this_thread::sleep_for(EXIT_POLL_INTERVAL);
			else
				pipeState = ReadOnce(pipe.readEnd.Get(), POLL_INTERVAL, result.output);
		}

		const int status = child.End();
		constexpr int SIGNAL_EXIT_CODE_BASE = 128;
		result.exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : SIGNAL_EXIT_CODE_BASE + WTERMSIG(status);
		result.end = forcedEnd.value_or(ChildProcessEnd::Exited);

		// Takes only what is already there: a process that left the group can still hold the pipe open.
		constexpr std::chrono::milliseconds noWait{0};

		while (ReadOnce(pipe.readEnd.Get(), noWait, result.output) == PipeState::Data) {
		}

		return result;
	}

	fs::path CurrentExecutablePath() {
		return fs::read_symlink("/proc/self/exe");
	}
#endif
}
