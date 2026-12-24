#include <RocketForgeLearner/Util/KeyPressDetector.h>

#ifdef _MSC_VER
#include <conio.h>

char RocketForge::KeyPressDetector::GetPressedChar() {
	return _getch();
}

#else
#include <unistd.h>
#include <termios.h>
#include <cstdio>
#include <cstdlib>

// Saves the terminal state before any change and restores it at exit,
// so a process that exits while the terminal is in raw, no-echo mode leaves it usable.
// Nothing is saved when stdin isn't a terminal, as inside Docker or with piped input.
namespace {
	struct termios s_originalTermios = {};
	bool s_termiosSaved = false;

	void EnsureTermiosRestored() {
		if (!isatty(STDIN_FILENO))
			return;
		if (!s_termiosSaved && tcgetattr(STDIN_FILENO, &s_originalTermios) == 0) {
			s_termiosSaved = true;
			std::atexit([]() {
				tcsetattr(STDIN_FILENO, TCSANOW, &s_originalTermios);
			});
		}
	}

	char ReadOneChar() {
		char buf = 0;
		if (read(STDIN_FILENO, &buf, 1) < 0)
			perror("read()");

		return buf;
	}
}

char RocketForge::KeyPressDetector::GetPressedChar() {
	// Without a terminal, no key can arrive: park the thread until a signal, such as SIGTERM from `docker stop`.
	// The host application's stop handler requests the stop, so the return value of pause() doesn't matter.
	if (!isatty(STDIN_FILENO)) {
		pause();
		return '\0';
	}

	EnsureTermiosRestored();

	// https://stackoverflow.com/questions/421860/capture-characters-from-standard-input-without-waiting-for-enter-to-be-pressed
	struct termios old = {};

	if (tcgetattr(STDIN_FILENO, &old) < 0) {
		// Without the current settings nothing could be restored, so read in the terminal's current mode.
		perror("tcgetattr()");
		return ReadOneChar();
	}

	struct termios raw = old;
	raw.c_lflag &= ~(ICANON | ECHO);
	raw.c_cc[VMIN] = 1;
	raw.c_cc[VTIME] = 0;
	if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) < 0)
		perror("tcsetattr ICANON");

	const char pressed = ReadOneChar();

	if (tcsetattr(STDIN_FILENO, TCSADRAIN, &old) < 0)
		perror("tcsetattr ~ICANON");

	return pressed;
}

#endif
