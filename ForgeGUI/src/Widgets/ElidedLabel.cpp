#include "Widgets/ElidedLabel.h"

#include <QFontMetrics>
#include <QPainter>
#include <QStyle>
#include <QStyleOption>

#include <algorithm>

namespace {
	/** Enough for a short word and the ellipsis. */
	constexpr const char* MinimumTextProbe = "Hoops…";
}

void ElidedLabel::SetPreferredWidth(int width) {
	m_preferredWidth = width;
	updateGeometry();
}

void ElidedLabel::SetElideMode(Qt::TextElideMode mode) {
	m_elideMode = mode;
	update();
}

int ElidedLabel::FrameWidth() const {
	return QLabel::sizeHint().width() - fontMetrics().horizontalAdvance(text());
}

QSize ElidedLabel::sizeHint() const {
	const QSize textHint = QLabel::sizeHint();
	return m_preferredWidth > 0 ? QSize(m_preferredWidth, textHint.height()) : textHint;
}

QSize ElidedLabel::minimumSizeHint() const {
	const QSize full = sizeHint();
	const int shortest = fontMetrics().horizontalAdvance(QString::fromUtf8(MinimumTextProbe)) + FrameWidth();

	return {std::min(full.width(), shortest), full.height()};
}

void ElidedLabel::paintEvent(QPaintEvent*) {
	QPainter painter(this);
	QStyleOption option;
	option.initFrom(this);
	style()->drawPrimitive(QStyle::PE_Widget, &option, &painter, this);

	const int sidePadding = FrameWidth() / 2;
	const QRect textRect = rect().adjusted(sidePadding, 0, -sidePadding, 0);
	const QString shown = fontMetrics().elidedText(text(), m_elideMode, textRect.width());
	style()->drawItemText(&painter, textRect, static_cast<int>(alignment()), option.palette, isEnabled(), shown, foregroundRole());
}
