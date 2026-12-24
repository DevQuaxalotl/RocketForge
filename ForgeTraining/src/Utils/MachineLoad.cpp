#include "MachineLoad.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <fstream>
#endif

#ifdef RG_CUDA_SUPPORT
#include <cuda_runtime_api.h>
#endif

namespace RocketForge {
	namespace {
		constexpr std::chrono::milliseconds SAMPLE_INTERVAL{100};

		/** A load above its limit can take enough from a benchmark to change which setting looks fastest. */
		constexpr double CPU_LIMIT = 0.15;
		constexpr double MEMORY_LIMIT = 0.80;
		constexpr double GPU_LIMIT = 0.20;
		constexpr double GPU_MEMORY_LIMIT = 0.30;

		std::string Percent(double fraction) {
			return std::to_string(std::lround(fraction * 100)) + "%";
		}

		/** The busy and total ticks of every CPU since boot. */
		struct CpuTicks {
			uint64_t idle = 0;
			uint64_t total = 0;
		};

		std::optional<double> BusyFraction(const CpuTicks& earlier, const CpuTicks& later) {
			if (later.total <= earlier.total || later.idle < earlier.idle)
				return std::nullopt;

			const double idle = (double)(later.idle - earlier.idle) / (double)(later.total - earlier.total);
			return std::clamp(1 - idle, 0.0, 1.0);
		}

		std::optional<CpuTicks> ParseCpuTicks(const std::string& statLine) {
			std::istringstream fields(statLine);
			std::string label;
			uint64_t user = 0, nice = 0, system = 0, idle = 0, ioWait = 0, irq = 0, softIrq = 0, steal = 0;
			if (!(fields >> label >> user >> nice >> system >> idle >> ioWait >> irq >> softIrq >> steal))
				return std::nullopt;

			const uint64_t idleTicks = idle + ioWait;
			return CpuTicks{.idle = idleTicks, .total = user + nice + system + idleTicks + irq + softIrq + steal};
		}

#ifdef _WIN32
		uint64_t ToTicks(const FILETIME& time) {
			return ((uint64_t)time.dwHighDateTime << 32) | time.dwLowDateTime;
		}

		std::optional<CpuTicks> ReadCpuTicks() {
			FILETIME idle{}, kernel{}, user{};
			if (!GetSystemTimes(&idle, &kernel, &user))
				return std::nullopt;

			// Windows counts idle time as kernel time too.
			return CpuTicks{.idle = ToTicks(idle), .total = ToTicks(kernel) + ToTicks(user)};
		}

		std::optional<double> ReadMemoryLoad() {
			MEMORYSTATUSEX status{.dwLength = sizeof(MEMORYSTATUSEX)};
			if (!GlobalMemoryStatusEx(&status) || status.ullTotalPhys == 0)
				return std::nullopt;

			return 1 - (double)status.ullAvailPhys / (double)status.ullTotalPhys;
		}
#else
		std::optional<CpuTicks> ReadCpuTicks() {
			std::ifstream file("/proc/stat");
			std::string line;
			std::getline(file, line);
			return ParseCpuTicks(line);
		}

		std::optional<double> ReadMemoryLoad() {
			std::ifstream file("/proc/meminfo");
			std::ostringstream text;
			text << file.rdbuf();
			return MemoryLoadFrom(text.str());
		}
#endif

		/** A library that the GPU driver installs. It's loaded at run time, so builds and machines without it still work. */
		class DriverLibrary {
		public:
			DriverLibrary() {
#ifdef _WIN32
				_handle = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
				_handle = dlopen("libnvidia-ml.so.1", RTLD_NOW);
#endif
			}

			~DriverLibrary() {
				if (!_handle)
					return;

#ifdef _WIN32
				FreeLibrary(_handle);
#else
				dlclose(_handle);
#endif
			}

			DriverLibrary(const DriverLibrary&) = delete;
			DriverLibrary& operator=(const DriverLibrary&) = delete;

			/** Sets function to the named export; false when the library or the export is missing. */
			template <typename Function>
			bool Find(const char* name, Function*& function) const {
				if (!_handle)
					return false;

#ifdef _WIN32
				function = reinterpret_cast<Function*>(GetProcAddress(_handle, name));
#else
				function = reinterpret_cast<Function*>(dlsym(_handle, name));
#endif
				return function != nullptr;
			}

		private:
#ifdef _WIN32
			HMODULE _handle = nullptr;
#else
			void* _handle = nullptr;
#endif
		};

		/** The PCI address of CUDA's first device, or "" without one. NVML and CUDA can number GPUs differently but agree on addresses. */
		std::string CudaDevicePciAddress() {
#ifdef RG_CUDA_SUPPORT
			constexpr int FIRST_DEVICE = 0;
			char address[32] = {};
			if (cudaDeviceGetPCIBusId(address, sizeof(address), FIRST_DEVICE) == cudaSuccess)
				return address;

			cudaGetLastError();
#endif
			return {};
		}

		/** Reads one GPU through NVML, the NVIDIA driver's monitoring library, whose C interface these declarations repeat. */
		class GpuMonitor {
		public:
			GpuMonitor() {
				const bool found = _library.Find("nvmlInit_v2", _init) && _library.Find("nvmlShutdown", _shutdown) &&
					_library.Find("nvmlDeviceGetHandleByIndex_v2", _handleByIndex) &&
					_library.Find("nvmlDeviceGetHandleByPciBusId_v2", _handleByPciAddress) &&
					_library.Find("nvmlDeviceGetUtilizationRates", _utilization) && _library.Find("nvmlDeviceGetMemoryInfo", _memory) &&
					_library.Find("nvmlDeviceGetName", _name);
				_initialized = found && _init() == NVML_OK;
				if (!_initialized)
					return;

				constexpr unsigned int FIRST_DEVICE = 0;
				const std::string address = CudaDevicePciAddress();
				const int status =
					address.empty() ? _handleByIndex(FIRST_DEVICE, &_device) : _handleByPciAddress(address.c_str(), &_device);
				if (status != NVML_OK)
					_device = nullptr;
			}

			~GpuMonitor() {
				if (_initialized)
					_shutdown();
			}

			GpuMonitor(const GpuMonitor&) = delete;
			GpuMonitor& operator=(const GpuMonitor&) = delete;

			void Sample() {
				Utilization utilization{};
				if (!_device || _utilization(_device, &utilization) != NVML_OK)
					return;

				_busyPercentSum += utilization.gpu;
				_samples++;
			}

			/** Fills in the GPU readings that worked. */
			void Report(MachineLoad& load) const {
				if (!_device)
					return;

				if (_samples > 0)
					load.gpu = _busyPercentSum / _samples / 100;

				Memory memory{};

				if (_memory(_device, &memory) == NVML_OK && memory.total > 0) {
					load.gpuMemory = (double)memory.used / (double)memory.total;
					load.gpuMemoryBytes = memory.total;
				}

				char name[96] = {};
				if (_name(_device, name, sizeof(name)) == NVML_OK)
					load.gpuName = name;
			}

		private:
			static constexpr int NVML_OK = 0;

			using Device = struct DeviceTag*;

			struct Utilization {
				unsigned int gpu;
				unsigned int memory;
			};

			struct Memory {
				unsigned long long total;
				unsigned long long free;
				unsigned long long used;
			};

			DriverLibrary _library;
			int (*_init)() = nullptr;
			int (*_shutdown)() = nullptr;
			int (*_handleByIndex)(unsigned int index, Device* device) = nullptr;
			int (*_handleByPciAddress)(const char* address, Device* device) = nullptr;
			int (*_utilization)(Device device, Utilization* utilization) = nullptr;
			int (*_memory)(Device device, Memory* memory) = nullptr;
			int (*_name)(Device device, char* name, unsigned int length) = nullptr;

			bool _initialized = false;
			Device _device = nullptr;
			double _busyPercentSum = 0;
			int _samples = 0;
		};
	}

	MachineLoad MeasureMachineLoad(std::chrono::milliseconds duration, const std::function<bool()>& stopRequested) {
		GpuMonitor gpu;
		const std::optional<CpuTicks> earlier = ReadCpuTicks();
		const auto end = std::chrono::steady_clock::now() + duration;

		do {
			std::this_thread::sleep_for(SAMPLE_INTERVAL);
			gpu.Sample();
		} while (std::chrono::steady_clock::now() < end && !(stopRequested && stopRequested()));

		MachineLoad load;
		const std::optional<CpuTicks> later = ReadCpuTicks();
		if (earlier && later)
			load.cpu = BusyFraction(*earlier, *later);

		load.memory = ReadMemoryLoad();
		gpu.Report(load);
		return load;
	}

	std::vector<std::string> DescribeHighLoad(const MachineLoad& load) {
		std::vector<std::string> warnings;

		const auto check = [&warnings](const char* name, const std::optional<double>& reading, double limit) {
			if (reading && *reading > limit)
				warnings.push_back(std::string(name) + " " + Percent(*reading) + " is above " + Percent(limit));
		};

		check("CPU", load.cpu, CPU_LIMIT);
		check("GPU", load.gpu, GPU_LIMIT);
		check("memory", load.memory, MEMORY_LIMIT);
		check("GPU memory", load.gpuMemory, GPU_MEMORY_LIMIT);
		return warnings;
	}

	std::string FormatMachineLoad(const MachineLoad& load) {
		std::string text;

		const auto append = [&text](const std::string& part) { text += (text.empty() ? "" : ", ") + part; };
		const auto appendReading = [&append](const char* name, const std::optional<double>& reading) {
			if (reading)
				append(std::string(name) + " " + Percent(*reading));
		};

		appendReading("CPU", load.cpu);
		appendReading("GPU", load.gpu);
		appendReading("memory", load.memory);
		appendReading("GPU memory", load.gpuMemory);

		if (!load.gpu)
			append("GPU load wasn't checked");

		return text;
	}

	std::optional<double> CpuLoadBetween(const std::string& earlierStat, const std::string& laterStat) {
		const std::optional<CpuTicks> earlier = ParseCpuTicks(earlierStat);
		const std::optional<CpuTicks> later = ParseCpuTicks(laterStat);
		if (!earlier || !later)
			return std::nullopt;

		return BusyFraction(*earlier, *later);
	}

	std::optional<double> MemoryLoadFrom(const std::string& meminfo) {
		std::optional<double> total, available;
		std::istringstream lines(meminfo);

		for (std::string line; std::getline(lines, line);) {
			std::istringstream fields(line);
			std::string name;
			double kilobytes = 0;
			if (!(fields >> name >> kilobytes))
				continue;

			if (name == "MemTotal:")
				total = kilobytes;
			else if (name == "MemAvailable:")
				available = kilobytes;
		}

		if (!total || !available || *total <= 0)
			return std::nullopt;

		return std::clamp(1 - *available / *total, 0.0, 1.0);
	}
}
