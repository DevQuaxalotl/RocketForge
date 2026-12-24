#pragma once

#include <QLabel>
#include <QSize>

class QPaintEvent;

/** A one-line label that gives up width when its layout is short of room and shortens its text with an ellipsis. */
class ElidedLabel : public QLabel {
	Q_OBJECT
public:
	using QLabel::QLabel;

	/** Asks for this width whatever the text is, so the label lines up with the same column in other rows. */
	void SetPreferredWidth(int width);

	/** Where the ellipsis goes; at the end by default. */
	void SetElideMode(Qt::TextElideMode mode);

	/** The preferred width when one is set, else room for the whole text. */
	QSize sizeHint() const override;

	/** Room for a short word, so a long text never widens its row. */
	QSize minimumSizeHint() const override;

protected:
	void paintEvent(QPaintEvent* event) override;

private:
	/** What the theme's border and padding take from the text. */
	int FrameWidth() const;

	/** 0 asks for the width of the text. */
	int m_preferredWidth = 0;

	Qt::TextElideMode m_elideMode = Qt::ElideRight;
};
