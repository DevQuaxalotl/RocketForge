#pragma once

#include "Logging/RunLogFile.h"

#include <streambuf>

namespace RocketForge {
	/**
	 * Sends every byte written through it to the stream it replaced and to the run log.
	 * It is unbuffered, so the log holds the text as soon as the writing thread has produced it.
	 */
	class TeeStreamBuf : public std::streambuf {
	public:
		/** downstream may be null, and must outlive the tee. */
		TeeStreamBuf(std::streambuf* downstream, RunLogFile& log) : _downstream(downstream), _log(log) {}

	protected:
		int_type overflow(int_type character) override;
		std::streamsize xsputn(const char* data, std::streamsize count) override;
		int sync() override;

	private:
		std::streambuf* _downstream;
		RunLogFile& _log;
	};
}
