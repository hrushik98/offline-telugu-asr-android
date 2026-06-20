package com.teluguasr.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Log
import java.nio.FloatBuffer
import kotlin.math.sqrt

/**
 * Live, utterance-level speaker diarization. For each finalized utterance we extract a CAM++
 * speaker embedding and assign it to a speaker via online cosine clustering (nearest centroid above
 * a threshold, else a new speaker). Speaker 0,1,2… map to a fixed color palette.
 */
class Diarizer(
    ortEnv: OrtEnvironment,
    modelPath: String,
    threads: Int,
    private val threshold: Float = 0.5f,
) {
    private val env = ortEnv
    private val session: OrtSession = run {
        val opts = OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(threads)
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        ortEnv.createSession(modelPath, opts)
    }

    private val centroids = ArrayList<FloatArray>()
    private val counts = ArrayList<Int>()

    /** Returns a 192-d L2-normalized embedding for the utterance, or null if the audio is too short. */
    fun embed(samples: FloatArray): FloatArray? {
        val (feats, t) = FbankExtractor.extract(samples)
        if (t <= 0) return null
        val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(feats), longArrayOf(1, t.toLong(), 80))
        val out = session.run(mapOf("x" to input))
        val emb = (out.get("embedding").get() as OnnxTensor).floatBuffer
        val v = FloatArray(emb.capacity()) { emb.get(it) }
        out.close(); input.close()
        var norm = 0f
        for (x in v) norm += x * x
        norm = sqrt(norm)
        if (norm > 0f) for (i in v.indices) v[i] /= norm
        return v
    }

    /** Assigns the embedding to an existing or new speaker; returns the speaker id (0-based). */
    @Synchronized
    fun assign(emb: FloatArray): Int {
        var best = -1
        var bestSim = -2f
        for (i in centroids.indices) {
            val sim = cosine(emb, centroids[i])
            if (sim > bestSim) { bestSim = sim; best = i }
        }
        if (best >= 0 && bestSim >= threshold) {
            // running-mean update, then renormalize
            val c = centroids[best]; val n = counts[best]
            for (j in c.indices) c[j] = (c[j] * n + emb[j]) / (n + 1)
            var norm = 0f; for (x in c) norm += x * x; norm = sqrt(norm)
            if (norm > 0f) for (j in c.indices) c[j] /= norm
            counts[best] = n + 1
            Log.i("TeluguASR", "DIARIZE speaker=$best sim=${"%.2f".format(bestSim)}")
            return best
        }
        centroids.add(emb.copyOf())
        counts.add(1)
        Log.i("TeluguASR", "DIARIZE new speaker=${centroids.size - 1} (bestSim=${"%.2f".format(bestSim)})")
        return centroids.size - 1
    }

    @Synchronized
    fun reset() { centroids.clear(); counts.clear() }

    fun close() = session.close()

    private fun cosine(a: FloatArray, b: FloatArray): Float {
        var d = 0f
        for (i in a.indices) d += a[i] * b[i]
        return d // inputs are normalized
    }

    companion object {
        // Distinct, high-contrast colors for speakers on the dark UI.
        val SPEAKER_COLORS = intArrayOf(
            0xFF7C5CFF.toInt(), // purple
            0xFF4DD0E1.toInt(), // cyan
            0xFFFFB74D.toInt(), // amber
            0xFF81C784.toInt(), // green
            0xFFE57373.toInt(), // red
            0xFFF06292.toInt(), // pink
            0xFFFFD54F.toInt(), // yellow
            0xFF9575CD.toInt(), // indigo
        )

        fun colorForSpeaker(id: Int): Int = SPEAKER_COLORS[id % SPEAKER_COLORS.size]
    }
}
