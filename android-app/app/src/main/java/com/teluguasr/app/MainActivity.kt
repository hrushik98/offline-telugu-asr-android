package com.teluguasr.app

import android.Manifest
import android.animation.ObjectAnimator
import android.animation.PropertyValuesHolder
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.animation.AccelerateDecelerateInterpolator
import android.widget.ImageButton
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.pytorch.IValue
import org.pytorch.Module
import org.pytorch.Tensor as PtTensor
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

private const val TAG = "TeluguASR"
private const val BLANK_ID = 256
private const val SAMPLE_RATE = 16000
private const val RECORD_PERMISSION_REQUEST = 1001

// Streaming (Path A: chunked re-decode of the current utterance) tunables.
private const val READ_CHUNK = 800               // 50 ms @ 16 kHz (smoother waveform + finer VAD)
private const val VAD_RMS_THRESHOLD = 0.012f     // speech vs silence on normalized [-1,1] samples
private const val SILENCE_HANGOVER_MS = 600      // sustained silence that finalizes an utterance
private const val MIN_UTTERANCE_MS = 300         // don't decode shorter than this
private const val MAX_UTTERANCE_MS = 14000       // force-finalize cap for a non-stop talker
private const val DECODE_INTERVAL_MS = 700       // re-decode cadence for live partials

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var titleText: TextView
    private lateinit var transcriptText: TextView
    private lateinit var partialText: TextView
    private lateinit var micButton: ImageButton
    private lateinit var waveformView: WaveformView
    private val mainHandler = Handler(Looper.getMainLooper())
    private var pulse: ObjectAnimator? = null

    private val accentColor = 0xFF7C5CFF.toInt()
    private val recordingColor = 0xFFE0566B.toInt()

    // Streaming state.
    private val isStreaming = AtomicBoolean(false)
    private val recordFinished = AtomicBoolean(true)
    private val pendingJob = AtomicReference<DecodeJob?>(null)
    private var audioRecord: AudioRecord? = null
    private var recordThread: Thread? = null
    private var decodeThread: Thread? = null

    private class DecodeJob(val samples: FloatArray, val isFinal: Boolean)

    // Engine state, built once and reused across inferences.
    @Volatile private var engineReady = false
    private val initLock = Any()
    private var ortEnv: OrtEnvironment? = null
    private var preprocessor: Module? = null
    private var encoderSession: OrtSession? = null
    private var ctcSession: OrtSession? = null
    private lateinit var maskIndices: IntArray
    private lateinit var teVocab: Array<String>
    @Volatile private var sharedReady = false

    private var cfgThreads = 0
    private var cfgEp = "cpu"

    // Selectable model bundles (read from filesDir/models/<dir>/). fp32 = best accuracy, int8 = fastest.
    private class ModelConfig(val id: String, val label: String, val dir: String, val encoder: String, val ctc: String)
    private val models = listOf(
        ModelConfig("accurate", "Accurate (fp32)", "fp32", "encoder.fp32.onnx", "ctc_decoder.fp32.onnx"),
        ModelConfig("fast", "Fast (int8)", "int8", "encoder.int8.onnx", "ctc_decoder.int8.onnx"),
    )
    @Volatile private var currentModel: ModelConfig = models[0]

    // Diarization: per-utterance speaker coloring.
    private var diarizer: Diarizer? = null
    private val segments = ArrayList<Pair<Int, String>>() // (speakerId, text)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        statusText = findViewById(R.id.statusText)
        titleText = findViewById(R.id.titleText)
        transcriptText = findViewById(R.id.transcriptText)
        partialText = findViewById(R.id.partialText)
        micButton = findViewById(R.id.micButton)
        waveformView = findViewById(R.id.waveformView)
        micButton.setOnClickListener { onRecordButtonClicked() }
        micButton.setOnLongClickListener { runTestClipPipeline(); true } // hidden: long-press = test clip
        titleText.setOnClickListener { showModelPicker() }
        updateModelLabel(currentModel)

        // Tunable for benchmarking via: adb shell am start ... --ei threads N --es ep cpu|xnnpack|nnapi --ez autorun true --ei bench K
        cfgThreads = intent.getIntExtra("threads", defaultThreads())
        cfgEp = intent.getStringExtra("ep") ?: "cpu"
        val autorun = intent.getBooleanExtra("autorun", false)
        val benchRuns = intent.getIntExtra("bench", 0)

        statusText.text = "Loading…"
        micButton.isEnabled = false
        Thread {
            try {
                initEngine()
                runOnUiThread {
                    statusText.text = "Tap the mic to start"
                    micButton.isEnabled = true
                }
                if (benchRuns > 0) benchTestClip(benchRuns)
                else if (autorun) {
                    val samples = loadWav(copyAssetToFile("test_clip.wav"))
                    try {
                        diarizer?.embed(samples)?.let { e ->
                            Log.i(TAG, "EMB first5: ${(0 until 5).map { "%.4f".format(e[it]) }}")
                        }
                    } catch (ex: Exception) { Log.w(TAG, "emb debug failed", ex) }
                    val (hyp, ms) = transcribe(samples)
                    Log.i(TAG, "TRANSCRIPT: $hyp")
                    Log.i(TAG, "LATENCY: ${ms}ms")
                    runOnUiThread { statusText.text = "Done in ${ms}ms"; transcriptText.text = hyp }
                }
            } catch (e: Exception) {
                Log.e(TAG, "engine init failed", e)
                runOnUiThread { statusText.text = "Init error: ${e.message}" }
            }
        }.start()
    }

    /**
     * Best measured config on Snapdragon 8 Gen 3 was the big-core count (~6), not all cores —
     * pulling in the efficiency cores regresses the encoder GEMM. Heuristic: drop 2 cores on
     * 8+ core SoCs (the typical little-core count), otherwise use all.
     */
    private fun defaultThreads(): Int {
        val cores = Runtime.getRuntime().availableProcessors()
        return if (cores >= 8) cores - 2 else cores
    }

    /** Runs the bundled test clip n times back-to-back, logging each latency (first = warmup). */
    private fun benchTestClip(n: Int) {
        val samples = loadWav(copyAssetToFile("test_clip.wav"))
        for (i in 0 until n) {
            val (hyp, ms) = transcribe(samples)
            Log.i(TAG, "BENCH run=$i LATENCY:${ms}ms")
            if (i == n - 1) {
                Log.i(TAG, "TRANSCRIPT: $hyp")
                runOnUiThread { statusText.text = "Bench done: ${ms}ms"; transcriptText.text = hyp }
            }
        }
    }

    private fun onRecordButtonClicked() {
        if (isStreaming.get()) {
            stopStreaming()
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), RECORD_PERMISSION_REQUEST)
        } else {
            startStreaming()
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == RECORD_PERMISSION_REQUEST) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startStreaming()
            } else {
                statusText.text = "Microphone permission denied"
            }
        }
    }

    private fun startStreaming() {
        val minBufSize = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val bufSize = maxOf(minBufSize, SAMPLE_RATE * 2)
        val record = AudioRecord(
            MediaRecorder.AudioSource.MIC, SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, bufSize
        )
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            statusText.text = "Failed to initialize microphone"
            return
        }
        audioRecord = record
        segments.clear()
        diarizer?.reset()
        pendingJob.set(null)
        isStreaming.set(true)
        recordFinished.set(false)
        setMicRecording(true)
        statusText.text = "Listening…"
        transcriptText.text = ""
        partialText.text = ""

        decodeThread = Thread { decodeLoop() }.also { it.start() }
        recordThread = Thread { captureLoop(record) }.also { it.start() }
    }

    private fun stopStreaming() {
        isStreaming.set(false)
        micButton.isEnabled = false
        statusText.text = "Finishing…"
        // Join off the UI thread: the capture loop submits any trailing final, then we let the
        // decode loop drain before declaring the stream finished.
        Thread {
            recordThread?.join()
            recordFinished.set(true)
            decodeThread?.join()
            runOnUiThread {
                setMicRecording(false)
                micButton.isEnabled = true
                statusText.text = "Tap the mic to start"
                partialText.text = ""
            }
        }.start()
    }

    /** Toggles the mic button between idle (purple mic) and recording (red stop + pulse), and the waveform. */
    private fun setMicRecording(recording: Boolean) {
        if (recording) {
            micButton.setImageResource(R.drawable.ic_stop)
            micButton.backgroundTintList = android.content.res.ColorStateList.valueOf(recordingColor)
            waveformView.setActive(true)
            pulse?.cancel()
            pulse = ObjectAnimator.ofPropertyValuesHolder(
                micButton,
                PropertyValuesHolder.ofFloat("scaleX", 1f, 1.12f),
                PropertyValuesHolder.ofFloat("scaleY", 1f, 1.12f)
            ).apply {
                duration = 650
                repeatCount = ObjectAnimator.INFINITE
                repeatMode = ObjectAnimator.REVERSE
                interpolator = AccelerateDecelerateInterpolator()
                start()
            }
        } else {
            pulse?.cancel()
            pulse = null
            micButton.scaleX = 1f
            micButton.scaleY = 1f
            micButton.setImageResource(R.drawable.ic_mic)
            micButton.backgroundTintList = android.content.res.ColorStateList.valueOf(accentColor)
            waveformView.setActive(false)
        }
    }

    /** Captures mic audio, segments it with an energy VAD, and submits decode jobs for the current utterance. */
    private fun captureLoop(record: AudioRecord) {
        val buf = ShortArray(READ_CHUNK)
        val chunkMs = READ_CHUNK * 1000 / SAMPLE_RATE
        val chunks = ArrayList<FloatArray>()
        var totalSamples = 0
        var silenceMs = 0
        var hasSpeech = false
        var prevChunk: FloatArray? = null   // 1-chunk lookback so the first word isn't clipped
        var lastDecodeAt = 0L

        record.startRecording()
        try {
            while (isStreaming.get()) {
                val n = record.read(buf, 0, READ_CHUNK)
                if (n <= 0) continue
                val f = FloatArray(n) { buf[it] / 32768f }
                val level = rms(f)
                // Feed the waveform (perceptual-ish scaling, clamped).
                val amp = (level * 6f).coerceIn(0f, 1f)
                mainHandler.post { waveformView.push(amp) }
                val speech = level > VAD_RMS_THRESHOLD

                if (!hasSpeech) {
                    if (speech) {
                        hasSpeech = true
                        prevChunk?.let { chunks.add(it); totalSamples += it.size }
                        chunks.add(f); totalSamples += n
                        silenceMs = 0
                        lastDecodeAt = System.currentTimeMillis()
                    } else {
                        prevChunk = f   // skip leading silence, keep only the latest chunk as lookback
                    }
                    continue
                }

                chunks.add(f); totalSamples += n
                silenceMs = if (speech) 0 else silenceMs + chunkMs

                val uttMs = totalSamples * 1000 / SAMPLE_RATE
                if (silenceMs >= SILENCE_HANGOVER_MS || uttMs >= MAX_UTTERANCE_MS) {
                    submitJob(flatten(chunks, totalSamples), isFinal = true)
                    chunks.clear(); totalSamples = 0; silenceMs = 0; hasSpeech = false; prevChunk = null
                } else if (uttMs >= MIN_UTTERANCE_MS &&
                    System.currentTimeMillis() - lastDecodeAt >= DECODE_INTERVAL_MS
                ) {
                    submitJob(flatten(chunks, totalSamples), isFinal = false)
                    lastDecodeAt = System.currentTimeMillis()
                }
            }
            // Flush a trailing partial utterance as a final when the user stops mid-sentence.
            if (hasSpeech && totalSamples > 0) {
                submitJob(flatten(chunks, totalSamples), isFinal = true)
            }
        } finally {
            record.stop()
            record.release()
            audioRecord = null
        }
    }

    private fun submitJob(samples: FloatArray, isFinal: Boolean) {
        if (isFinal) {
            pendingJob.set(DecodeJob(samples, true))
        } else {
            // Only the latest partial matters; never clobber a pending final.
            val cur = pendingJob.get()
            if (cur == null || !cur.isFinal) pendingJob.set(DecodeJob(samples, false))
        }
    }

    /** Single-consumer loop: decodes the most recent pending job and updates the UI. */
    private fun decodeLoop() {
        while (!recordFinished.get() || pendingJob.get() != null) {
            val job = pendingJob.getAndSet(null)
            if (job == null) {
                Thread.sleep(15)
                continue
            }
            try {
                val (hyp, ms) = transcribe(job.samples)
                if (job.isFinal) {
                    // Diarize the finalized utterance (speaker embedding + online clustering).
                    val sid = if (hyp.isNotEmpty()) {
                        val emb = try { diarizer?.embed(job.samples) } catch (e: Exception) {
                            Log.w(TAG, "embed failed", e); null
                        }
                        if (emb != null) diarizer!!.assign(emb) else 0
                    } else -1
                    Log.i(TAG, "FINAL (${ms}ms) spk=$sid: $hyp")
                    runOnUiThread {
                        if (hyp.isNotEmpty()) { segments.add(Pair(sid, hyp)); renderTranscript() }
                        partialText.text = ""
                        if (isStreaming.get()) statusText.text = "Listening…"
                    }
                } else {
                    Log.i(TAG, "PARTIAL (${ms}ms): $hyp")
                    runOnUiThread {
                        partialText.text = hyp
                        statusText.text = "Transcribing… (${ms}ms)"
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "streaming decode failed", e)
            }
        }
    }

    /** Rebuilds the committed transcript with each speaker's segment in its assigned color. */
    private fun renderTranscript() {
        val sb = android.text.SpannableStringBuilder()
        for ((i, seg) in segments.withIndex()) {
            if (i > 0) sb.append(" ")
            val start = sb.length
            sb.append(seg.second)
            sb.setSpan(
                android.text.style.ForegroundColorSpan(Diarizer.colorForSpeaker(seg.first)),
                start, sb.length, android.text.Spannable.SPAN_EXCLUSIVE_EXCLUSIVE
            )
        }
        transcriptText.text = sb
    }

    private fun rms(x: FloatArray): Float {
        var sum = 0.0
        for (v in x) sum += v.toDouble() * v
        return Math.sqrt(sum / x.size).toFloat()
    }

    private fun flatten(chunks: List<FloatArray>, total: Int): FloatArray {
        val out = FloatArray(total)
        var off = 0
        for (c in chunks) { System.arraycopy(c, 0, out, off, c.size); off += c.size }
        return out
    }

    private fun runTestClipPipeline() {
        statusText.text = "Running..."
        transcriptText.text = ""
        runInference {
            val wavFile = copyAssetToFile("test_clip.wav")
            transcribe(loadWav(wavFile))
        }
    }

    private fun runInference(block: () -> Pair<String, Long>) {
        Thread {
            try {
                val (hyp, latencyMs) = block()
                Log.i(TAG, "TRANSCRIPT: $hyp")
                Log.i(TAG, "LATENCY: ${latencyMs}ms")
                runOnUiThread {
                    statusText.text = "Done in ${latencyMs}ms"
                    transcriptText.text = hyp
                }
            } catch (e: Exception) {
                Log.e(TAG, "pipeline failed", e)
                runOnUiThread { statusText.text = "Error: ${e.message}" }
            }
        }.start()
    }

    private fun modelsDir(): File = File(filesDir, "models")

    /**
     * adb push lands files in getExternalFilesDir (FUSE-backed /sdcard), where reads work
     * but ONNX Runtime's mmap of the external-data file fails with EACCES. Stage a copy on
     * internal storage (real ext4, mmap-safe) on first run.
     */
    private fun ensureModelsOnInternalStorage() {
        // Models are pushed directly into internal storage via `adb shell run-as <pkg> sh -c 'cat > ...'`
        // (external/FUSE storage paths are unreliable to read back for large files on this device/OS combo).
        modelsDir().mkdirs()
    }

    private fun copyAssetToFile(assetName: String): File {
        val outFile = File(cacheDir, assetName)
        if (!outFile.exists()) {
            assets.open(assetName).use { input ->
                FileOutputStream(outFile).use { output -> input.copyTo(output) }
            }
        }
        return outFile
    }

    private fun readAssetJsonIntArray(assetName: String): IntArray {
        val text = assets.open(assetName).bufferedReader().use { it.readText() }
        val arr = JSONArray(text)
        return IntArray(arr.length()) { arr.getInt(it) }
    }

    private fun readAssetJsonStringArray(assetName: String): Array<String> {
        val text = assets.open(assetName).bufferedReader().use { it.readText() }
        val arr = JSONArray(text)
        return Array(arr.length()) { arr.getString(it) }
    }

    /** Reads a 16-bit PCM WAV (mono or interpreted as mono by averaging channels), returns float32 samples normalized to [-1, 1]. */
    private fun loadWav(file: File): FloatArray {
        RandomAccessFile(file, "r").use { raf ->
            val header = ByteArray(12)
            raf.readFully(header)
            require(String(header, 0, 4) == "RIFF" && String(header, 8, 4) == "WAVE") { "not a WAV file" }

            var numChannels = 1
            var sampleRate = 16000
            var bitsPerSample = 16
            var dataOffset = -1L
            var dataSize = -1

            while (true) {
                val chunkHeader = ByteArray(8)
                val read = raf.read(chunkHeader)
                if (read < 8) break
                val chunkId = String(chunkHeader, 0, 4)
                val chunkSize = ByteBuffer.wrap(chunkHeader, 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
                when (chunkId) {
                    "fmt " -> {
                        val fmt = ByteArray(chunkSize)
                        raf.readFully(fmt)
                        val bb = ByteBuffer.wrap(fmt).order(ByteOrder.LITTLE_ENDIAN)
                        bb.short // audio format
                        numChannels = bb.short.toInt()
                        sampleRate = bb.int
                        bb.int // byte rate
                        bb.short // block align
                        bitsPerSample = bb.short.toInt()
                    }
                    "data" -> {
                        dataOffset = raf.filePointer
                        dataSize = chunkSize
                        raf.seek(raf.filePointer + chunkSize)
                    }
                    else -> raf.seek(raf.filePointer + chunkSize)
                }
                if (chunkSize % 2 != 0) raf.seek(raf.filePointer + 1) // padding
            }

            require(dataOffset >= 0) { "no data chunk found" }
            require(bitsPerSample == 16) { "expected 16-bit PCM, got $bitsPerSample" }
            require(sampleRate == 16000) { "expected 16kHz wav, got $sampleRate" }

            raf.seek(dataOffset)
            val bytes = ByteArray(dataSize)
            raf.readFully(bytes)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val totalSamples = dataSize / 2 / numChannels
            val out = FloatArray(totalSamples)
            for (i in 0 until totalSamples) {
                var sum = 0
                for (c in 0 until numChannels) {
                    sum += bb.short.toInt()
                }
                out[i] = (sum.toFloat() / numChannels) / 32768f
            }
            return out
        }
    }

    /** Full engine init: shared pieces (preprocessor, vocab, diarizer) + the current model's sessions. */
    private fun initEngine() {
        initShared()
        loadModel(currentModel)
    }

    /** Preprocessor, vocab/mask, ORT env, and the speaker-embedding diarizer — built once. */
    private fun initShared() {
        if (sharedReady) return
        synchronized(initLock) {
            if (sharedReady) return
            maskIndices = readAssetJsonIntArray("te_mask_indices.json")
            teVocab = readAssetJsonStringArray("te_vocab.json")
            preprocessor = Module.load(copyAssetToFile("preprocessor.ts").absolutePath)
            ensureModelsOnInternalStorage()
            val env = OrtEnvironment.getEnvironment()
            ortEnv = env
            diarizer = Diarizer(env, copyAssetToFile("campplus.onnx").absolutePath, cfgThreads)
            sharedReady = true
        }
    }

    /** (Re)builds just the encoder + CTC sessions for the given model bundle, then warms up. */
    private fun loadModel(cfg: ModelConfig) {
        synchronized(initLock) {
            engineReady = false
            encoderSession?.close(); ctcSession?.close()
            encoderSession = null; ctcSession = null
            val env = ortEnv!!
            val dir = File(modelsDir(), cfg.dir)
            val t0 = System.nanoTime()
            encoderSession = env.createSession(File(dir, cfg.encoder).absolutePath, buildOptions(cfgEp))
            // CTC head is tiny; keep it on the plain CPU EP regardless of the encoder EP.
            ctcSession = env.createSession(File(dir, cfg.ctc).absolutePath, buildOptions("cpu"))
            currentModel = cfg
            engineReady = true
            Log.i(TAG, "LOAD_MODEL ${cfg.id} INIT_MS:${(System.nanoTime() - t0) / 1_000_000} threads=$cfgThreads")

            // Warm up GEMM prepacking / allocator so the first real transcription runs at warm speed.
            try {
                val tw = System.nanoTime()
                transcribe(FloatArray(SAMPLE_RATE) { 1e-4f })
                Log.i(TAG, "WARMUP_MS:${(System.nanoTime() - tw) / 1_000_000}")
            } catch (e: Exception) {
                Log.w(TAG, "warmup failed (non-fatal)", e)
            }
        }
    }

    /** Opens the model picker (only when idle). */
    private fun showModelPicker() {
        if (isStreaming.get()) return
        val labels = models.map { it.label + (if (it.id == currentModel.id) "  ✓" else "") }.toTypedArray()
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle("Model")
            .setItems(labels) { _, which ->
                val cfg = models[which]
                if (cfg.id == currentModel.id) return@setItems
                statusText.text = "Loading ${cfg.label}…"
                micButton.isEnabled = false
                updateModelLabel(cfg)
                Thread {
                    try {
                        loadModel(cfg)
                        runOnUiThread {
                            statusText.text = "Tap the mic to start"
                            micButton.isEnabled = true
                        }
                    } catch (e: Exception) {
                        Log.e(TAG, "model switch failed", e)
                        runOnUiThread { statusText.text = "Load error: ${e.message}" }
                    }
                }.start()
            }
            .show()
    }

    private fun updateModelLabel(cfg: ModelConfig) {
        runOnUiThread { titleText.text = "Telugu Speech · ${cfg.label} ▾" }
    }

    private fun buildOptions(ep: String): OrtSession.SessionOptions {
        val o = OrtSession.SessionOptions()
        o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        o.setMemoryPatternOptimization(true)
        o.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
        when (ep) {
            "nnapi" -> {
                try {
                    o.addNnapi()
                    o.setIntraOpNumThreads(cfgThreads)
                } catch (e: Exception) {
                    Log.w(TAG, "NNAPI EP unavailable, falling back to CPU", e)
                    o.setIntraOpNumThreads(cfgThreads)
                }
            }
            "xnnpack" -> {
                try {
                    o.addXnnpack(mapOf("intra_op_num_threads" to cfgThreads.toString()))
                    o.setIntraOpNumThreads(1) // XNNPACK manages its own threadpool
                } catch (e: Exception) {
                    Log.w(TAG, "XNNPACK EP unavailable, falling back to CPU", e)
                    o.setIntraOpNumThreads(cfgThreads)
                }
            }
            else -> o.setIntraOpNumThreads(cfgThreads)
        }
        return o
    }

    private fun transcribe(samples: FloatArray): Pair<String, Long> {
        val env = ortEnv!!
        val prep = preprocessor!!
        val enc = encoderSession!!
        val ctc = ctcSession!!
        val mask = maskIndices

        val t0 = System.nanoTime()

        // input_signal: [1, numSamples] float32 ; length: [1] int64
        val inputSignal = PtTensor.fromBlob(samples, longArrayOf(1, samples.size.toLong()))
        val lengthIn = PtTensor.fromBlob(longArrayOf(samples.size.toLong()), longArrayOf(1))
        val prepOut = prep.forward(IValue.from(inputSignal), IValue.from(lengthIn)).toTuple()
        val audioSignalT = prepOut[0].toTensor()
        val lengthT = prepOut[1].toTensor()
        val tPrep = System.nanoTime()

        val audioSignalOrt = OnnxTensor.createTensor(env, FloatBuffer.wrap(audioSignalT.dataAsFloatArray), audioSignalT.shape())
        val lengthOrt = OnnxTensor.createTensor(env, LongBuffer.wrap(longTensorData(lengthT)), lengthT.shape())

        val encoderOut = enc.run(mapOf("audio_signal" to audioSignalOrt, "length" to lengthOrt))
        val outputsTensor = encoderOut.get("outputs").get() as OnnxTensor
        val tEnc = System.nanoTime()

        val ctcOut = ctc.run(mapOf("encoder_output" to outputsTensor))
        val logprobsTensor = ctcOut.get("logprobs").get() as OnnxTensor
        val shape = logprobsTensor.info.shape // [1, T, fullVocab]
        val numFrames = shape[1].toInt()
        val vocabStride = shape[2].toInt()
        val fb = logprobsTensor.floatBuffer
        val tCtc = System.nanoTime()

        // Greedy CTC: argmax over the language-masked subset (argmax(log_softmax(x)) == argmax(x),
        // so the softmax math is unnecessary), collapse repeats, drop blanks. Read straight from the
        // float buffer to avoid materializing the [T, fullVocab] tensor into nested Java arrays.
        val sb = StringBuilder()
        var prev = -1
        for (t in 0 until numFrames) {
            val base = t * vocabStride
            var bestIdx = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (i in mask.indices) {
                val v = fb.get(base + mask[i])
                if (v > bestVal) { bestVal = v; bestIdx = i }
            }
            if (bestIdx != prev) {
                if (bestIdx != BLANK_ID) sb.append(teVocab[bestIdx])
                prev = bestIdx
            }
        }
        val hyp = sb.toString().replace("▁", " ").trim()

        // Release per-run native resources but keep the cached sessions alive.
        ctcOut.close()
        encoderOut.close()
        audioSignalOrt.close()
        lengthOrt.close()

        val t1 = System.nanoTime()
        Log.i(TAG, "PREP_MS:${(tPrep - t0) / 1_000_000} ENC_MS:${(tEnc - tPrep) / 1_000_000} " +
                "CTC_MS:${(tCtc - tEnc) / 1_000_000} DEC_MS:${(t1 - tCtc) / 1_000_000} frames=$numFrames")
        return Pair(hyp, (t1 - t0) / 1_000_000)
    }

    private fun longTensorData(t: PtTensor): LongArray {
        return try {
            t.dataAsLongArray
        } catch (e: IllegalStateException) {
            t.dataAsIntArray.map { it.toLong() }.toLongArray()
        }
    }
}
