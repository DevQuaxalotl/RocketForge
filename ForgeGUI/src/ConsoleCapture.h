#pragma once

#include <QObject>
#include <QString>

#include <map>
#include <mutex>
#include <streambuf>
#include <string>
#include <thread>

/**
 * ConsoleCapture
 *
 * A std::streambuf subclass that intercepts everything written to std::cout
 * and re-emits each complete line as a Qt signal. This lets the GUI display
 * training output in a QPlainTextEdit without a visible Windows console.
 *
 * Usage:
 *   m_capture = new ConsoleCapture(this);
 *   std::cout.rdbuf(m_capture);      // redirect cout → ConsoleCapture
 *   connect(m_capture, &ConsoleCapture::LineReceived, ...);
 *
 * The original rdbuf should be restored before this object is destroyed
 * (e.g. call std::cout.rdbuf(nullptr) in the owner's destructor).
 * The run log tees onto this buffer, so reset it first.
 *
 * Thread safety: any number of threads may write at once. A line is put together from one thread's writes,
 * so two threads that print at the same time never end up in the same line.
 * LineReceived is emitted on whichever thread writes to cout.
 * Connect it with Qt::QueuedConnection when the slot lives on the UI thread.
 */
class ConsoleCapture : public QObject, public std::streambuf
{
    Q_OBJECT

public:
    explicit ConsoleCapture(QObject* parent = nullptr) : QObject(parent) {}

signals:
    /** Emitted once per complete line (newline stripped). */
    void LineReceived(const QString& line);

protected:
    /**
     * Called by the C++ runtime for single-character writes.
     * Appends the character to the calling thread's line; emits LineReceived
     * whenever a newline is encountered.
     */
    int overflow(int c) override
    {
        if (c == EOF)
            return c;

        const char character = static_cast<char>(c);
        xsputn(&character, 1);
        return c;
    }

    /**
     * Called by the C++ runtime for bulk string writes (e.g. std::cout << str).
     * Emits one line for every newline in the text.
     */
    std::streamsize xsputn(const char* s, std::streamsize n) override
    {
        std::string text = TakeUnfinishedLine();
        text.append(s, static_cast<size_t>(n));

        size_t start = 0;

        for (size_t end = text.find('\n'); end != std::string::npos; end = text.find('\n', start)) {
            EmitLine(text.substr(start, end - start));
            start = end + 1;
        }

        if (start < text.size()) {
            const std::lock_guard lock(m_mutex);
            m_unfinishedLines[std::this_thread::get_id()] = text.substr(start);
        }

        return n;
    }

    /**
     * Called when the stream is explicitly flushed (e.g. std::cout << std::flush).
     * Emits the calling thread's partial line, if it has one that has not yet ended with a newline.
     */
    int sync() override
    {
        const std::string line = TakeUnfinishedLine();
        if (!line.empty())
            EmitLine(line);
        return 0;
    }

private:
    /** Removes and returns what the calling thread has written since its last complete line. */
    std::string TakeUnfinishedLine() {
        const std::lock_guard lock(m_mutex);
        const auto node = m_unfinishedLines.extract(std::this_thread::get_id());
        return node ? node.mapped() : std::string();
    }

    /** Emits text without a trailing CR. Call it without the lock, since a connected slot may print too. */
    void EmitLine(const std::string& text) {
        QString line = QString::fromStdString(text);
        if (line.endsWith('\r'))  line.chop(1);
        emit LineReceived(line);
    }

    std::mutex m_mutex;

    /**
     * Each writing thread's text since its last newline; a thread has an entry only while it has such text.
     * A thread that ends in the middle of a line leaves its text here, and a later thread given the same id completes it.
     */
    std::map<std::thread::id, std::string> m_unfinishedLines;
};
