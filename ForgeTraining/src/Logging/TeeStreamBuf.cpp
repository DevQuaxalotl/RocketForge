#include "Logging/TeeStreamBuf.h"

RocketForge::TeeStreamBuf::int_type RocketForge::TeeStreamBuf::overflow(int_type character) {
	if (traits_type::eq_int_type(character, traits_type::eof()))
		return traits_type::not_eof(character);

	// A failure downstream, such as a closed terminal, isn't passed on:
	// the stream would stop writing altogether, and the log would miss the rest of the run.
	const char byte = traits_type::to_char_type(character);
	_log.Write(std::string_view(&byte, 1));
	if (_downstream)
		_downstream->sputc(byte);

	return character;
}

std::streamsize RocketForge::TeeStreamBuf::xsputn(const char* data, std::streamsize count) {
	_log.Write(std::string_view(data, static_cast<size_t>(count)));

	if (_downstream)
		_downstream->sputn(data, count);

	return count;
}

int RocketForge::TeeStreamBuf::sync() {
	if (_downstream)
		_downstream->pubsync();

	return 0;
}
