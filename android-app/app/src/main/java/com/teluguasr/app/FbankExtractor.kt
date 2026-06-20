package com.teluguasr.app

import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Kaldi-compatible 80-dim log-mel fbank, matching torchaudio.compliance.kaldi.fbank defaults
 * (frame 25ms / shift 10ms, povey window, preemphasis 0.97, DC removal, power spectrum, 512-pt FFT,
 * mel 20-8000 Hz) followed by per-utterance mean normalization. This is the input the 3D-Speaker
 * CAM++ speaker-embedding model expects.
 */
object FbankExtractor {
    private const val SR = 16000
    private const val FRAME_LEN = 400          // 25 ms
    private const val FRAME_SHIFT = 160         // 10 ms
    private const val NUM_MEL = 80
    private const val FFT = 512
    private const val FFT_BINS = FFT / 2 + 1    // 257
    private const val PREEMPH = 0.97f
    private const val EPS = 1.1920928955078125e-07f

    private val povey = FloatArray(FRAME_LEN) { n ->
        (0.5 - 0.5 * cos(2.0 * Math.PI * n / (FRAME_LEN - 1))).pow(0.85).toFloat()
    }

    // Mel filterbank weights [NUM_MEL][FFT_BINS]; bin FFT_BINS-1 (Nyquist) stays 0 (Kaldi pads it).
    private val melBanks: Array<FloatArray> = buildMelBanks()

    // FFT scratch (single-threaded use: diarization runs on the decode thread).
    private val re = FloatArray(FFT)
    private val im = FloatArray(FFT)
    private val bitrev = IntArray(FFT).also { br ->
        var j = 0
        for (i in 0 until FFT) {
            br[i] = j
            var bit = FFT shr 1
            while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }
            j = j or bit
        }
    }

    private fun melScale(f: Double) = 1127.0 * ln(1.0 + f / 700.0)

    private fun buildMelBanks(): Array<FloatArray> {
        val numFftBins = FFT / 2 // 256, as in Kaldi/torchaudio
        val fftBinWidth = SR.toDouble() / FFT
        val melLow = melScale(20.0)
        val melHigh = melScale(8000.0)
        val melDelta = (melHigh - melLow) / (NUM_MEL + 1)
        val banks = Array(NUM_MEL) { FloatArray(FFT_BINS) }
        for (m in 0 until NUM_MEL) {
            val left = melLow + m * melDelta
            val center = melLow + (m + 1) * melDelta
            val right = melLow + (m + 2) * melDelta
            for (k in 0 until numFftBins) {
                val mel = melScale(fftBinWidth * k)
                val up = (mel - left) / (center - left)
                val down = (right - mel) / (right - center)
                val w = max(0.0, min(up, down))
                banks[m][k] = w.toFloat()
            }
        }
        return banks
    }

    /** samples: mono float in [-1,1] @16kHz. Returns Pair(flattened [T*80] features, T). */
    fun extract(samples: FloatArray): Pair<FloatArray, Int> {
        val n = samples.size
        val numFrames = if (n >= FRAME_LEN) 1 + (n - FRAME_LEN) / FRAME_SHIFT else 0
        if (numFrames <= 0) return Pair(FloatArray(0), 0)
        val feats = FloatArray(numFrames * NUM_MEL)
        val frame = FloatArray(FRAME_LEN)

        for (t in 0 until numFrames) {
            val start = t * FRAME_SHIFT
            var mean = 0f
            for (i in 0 until FRAME_LEN) { val s = samples[start + i] * 32768f; frame[i] = s; mean += s }
            mean /= FRAME_LEN
            for (i in 0 until FRAME_LEN) frame[i] -= mean            // remove DC offset
            for (i in FRAME_LEN - 1 downTo 1) frame[i] -= PREEMPH * frame[i - 1]
            frame[0] -= PREEMPH * frame[0]                           // preemphasis
            for (i in 0 until FRAME_LEN) frame[i] *= povey[i]        // window

            // FFT of zero-padded frame
            for (i in 0 until FFT) { im[i] = 0f; re[i] = if (i < FRAME_LEN) frame[i] else 0f }
            fft()

            val base = t * NUM_MEL
            for (m in 0 until NUM_MEL) {
                val bank = melBanks[m]
                var e = 0f
                for (k in 0 until FFT_BINS) {
                    val w = bank[k]
                    if (w != 0f) e += w * (re[k] * re[k] + im[k] * im[k])  // power spectrum
                }
                feats[base + m] = ln(max(e, EPS))
            }
        }

        // Per-utterance mean normalization (subtract per-mel mean over time).
        for (m in 0 until NUM_MEL) {
            var mean = 0f
            var idx = m
            while (idx < feats.size) { mean += feats[idx]; idx += NUM_MEL }
            mean /= numFrames
            idx = m
            while (idx < feats.size) { feats[idx] -= mean; idx += NUM_MEL }
        }
        return Pair(feats, numFrames)
    }

    /** In-place iterative radix-2 FFT on re[]/im[] (length FFT). */
    private fun fft() {
        for (i in 0 until FFT) {
            val j = bitrev[i]
            if (j > i) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        while (len <= FFT) {
            val ang = -2.0 * Math.PI / len
            val wr = cos(ang).toFloat()
            val wi = kotlin.math.sin(ang).toFloat()
            var i = 0
            while (i < FFT) {
                var curR = 1f; var curI = 0f
                for (k in 0 until len / 2) {
                    val aR = re[i + k]; val aI = im[i + k]
                    val bR = re[i + k + len / 2]; val bI = im[i + k + len / 2]
                    val tR = curR * bR - curI * bI
                    val tI = curR * bI + curI * bR
                    re[i + k] = aR + tR; im[i + k] = aI + tI
                    re[i + k + len / 2] = aR - tR; im[i + k + len / 2] = aI - tI
                    val nR = curR * wr - curI * wi
                    curI = curR * wi + curI * wr
                    curR = nR
                }
                i += len
            }
            len = len shl 1
        }
    }
}
