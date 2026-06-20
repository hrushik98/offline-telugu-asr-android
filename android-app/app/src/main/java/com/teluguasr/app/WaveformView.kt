package com.teluguasr.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

/**
 * A lightweight scrolling-bar waveform. The capture loop feeds it a normalized amplitude per audio
 * chunk via [push]; bars scroll left so the most recent sound is on the right. When inactive it
 * settles to a flat idle line.
 */
class WaveformView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null, defStyle: Int = 0
) : View(context, attrs, defStyle) {

    private val barCount = 56
    private val amps = FloatArray(barCount)
    private var head = 0
    private var active = false

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF7C5CFF.toInt()
        style = Paint.Style.FILL
    }

    /** amp expected in [0,1]; call from any thread. */
    fun push(amp: Float) {
        amps[head] = amp.coerceIn(0f, 1f)
        head = (head + 1) % barCount
        postInvalidateOnAnimation()
    }

    fun setActive(a: Boolean) {
        active = a
        if (!a) amps.fill(0f)
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        val cy = h / 2f
        val slot = w / barCount
        val barW = slot * 0.5f
        paint.alpha = if (active) 255 else 70

        for (i in 0 until barCount) {
            val amp = amps[(head + i) % barCount]
            val barH = h * 0.06f + amp * (h * 0.88f)
            val cx = i * slot + slot / 2f
            val left = cx - barW / 2f
            val top = cy - barH / 2f
            val bottom = cy + barH / 2f
            canvas.drawRoundRect(left, top, left + barW, bottom, barW / 2f, barW / 2f, paint)
        }
    }
}
