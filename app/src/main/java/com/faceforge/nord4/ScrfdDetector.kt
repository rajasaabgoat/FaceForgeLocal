package com.faceforge.nord4

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class ScrfdDetector(private val context: Context) {

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessionLock = Any()
    private var session: OrtSession? = null

    private data class Candidate(
        val score: Float,
        val box: RectF,
        val kps: Array<FloatArray>
    )

    private fun ensureSessionLocked(): OrtSession? {
        if (session != null) return session
        val file = ModelDownloadManager.getModelFile(context, "det_10g.onnx")
        if (!file.exists() || file.length() < 15_000_000L) return null
        return try {
            OrtSession.SessionOptions().use { opts ->
                opts.setIntraOpNumThreads(4)
                opts.setInterOpNumThreads(1)
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                opts.setCPUArenaAllocator(false)
                opts.setMemoryPatternOptimization(false)
                ortEnv.createSession(file.absolutePath, opts).also { session = it }
            }
        } catch (_: Throwable) {
            null
        }
    }

    fun close() {
        synchronized(sessionLock) {
            try {
                session?.close()
            } catch (_: Throwable) {
            }
            session = null
        }
    }

    fun detect(bitmap: Bitmap, scoreThreshold: Float = 0.40f, nmsThreshold: Float = 0.40f): List<DetectedFaceLandmarks> {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) return emptyList()

        return synchronized(sessionLock) {
            val ortSession = ensureSessionLocked() ?: return@synchronized emptyList()

            val inputSize = 640
            val scale = min(inputSize.toFloat() / bitmap.width, inputSize.toFloat() / bitmap.height)
            if (scale <= 0f || scale.isNaN() || scale.isInfinite()) return@synchronized emptyList()

            val scaledW = (bitmap.width * scale).roundToInt().coerceIn(1, inputSize)
            val scaledH = (bitmap.height * scale).roundToInt().coerceIn(1, inputSize)

            var letterbox: Bitmap? = null
            try {
                letterbox = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(letterbox)
                canvas.drawColor(Color.BLACK)
                val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
                canvas.drawBitmap(bitmap, null, RectF(0f, 0f, scaledW.toFloat(), scaledH.toFloat()), paint)

                val planeSize = inputSize * inputSize
                val pixels = IntArray(planeSize)
                letterbox.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

                val directBuf: FloatBuffer = ByteBuffer
                    .allocateDirect(3 * planeSize * 4)
                    .order(ByteOrder.nativeOrder())
                    .asFloatBuffer()

                val invStd = 1.0f / 128.0f
                for (i in 0 until planeSize) {
                    val r = (pixels[i] shr 16) and 0xFF
                    directBuf.put(i, (r - 127.5f) * invStd)
                }
                val gOffset = planeSize
                for (i in 0 until planeSize) {
                    val g = (pixels[i] shr 8) and 0xFF
                    directBuf.put(gOffset + i, (g - 127.5f) * invStd)
                }
                val bOffset = 2 * planeSize
                for (i in 0 until planeSize) {
                    val b = pixels[i] and 0xFF
                    directBuf.put(bOffset + i, (b - 127.5f) * invStd)
                }
                directBuf.rewind()

                val inputName = ortSession.inputNames.firstOrNull() ?: return@synchronized emptyList()
                val shape = longArrayOf(1L, 3L, inputSize.toLong(), inputSize.toLong())

                OnnxTensor.createTensor(ortEnv, directBuf, shape).use { inputTensor ->
                    ortSession.run(mapOf(inputName to inputTensor)).use { results ->
                        val scoresByStride = HashMap<Int, FloatArray>()
                        val bboxesByStride = HashMap<Int, FloatArray>()
                        val kpsByStride = HashMap<Int, FloatArray>()

                        for (i in 0 until results.size()) {
                            val tensor = results[i] as? OnnxTensor ?: continue
                            val info = tensor.info as? TensorInfo ?: continue
                            val dims = info.shape
                            if (dims.isEmpty()) continue

                            val cols = dims.last().toInt()
                            var rows = 1L
                            for (d in 0 until dims.size - 1) rows *= dims[d]
                            val stride = when (rows.toInt()) {
                                12800 -> 8
                                3200 -> 16
                                800 -> 32
                                else -> continue
                            }

                            val fb = tensor.floatBuffer ?: continue
                            fb.rewind()
                            val arr = FloatArray(fb.remaining())
                            fb.get(arr)

                            when (cols) {
                                1 -> scoresByStride[stride] = arr
                                4 -> bboxesByStride[stride] = arr
                                10 -> kpsByStride[stride] = arr
                            }
                        }

                        val candidates = mutableListOf<Candidate>()
                        val invScale = 1.0f / scale

                        for (stride in intArrayOf(8, 16, 32)) {
                            val scores = scoresByStride[stride] ?: continue
                            val bboxes = bboxesByStride[stride] ?: continue
                            val kps = kpsByStride[stride] ?: continue

                            val gridW = inputSize / stride
                            val numAnchors = 2
                            val total = scores.size

                            for (idx in 0 until total) {
                                val score = scores[idx]
                                if (score < scoreThreshold) continue

                                val bIdx = idx * 4
                                val kIdx = idx * 10
                                if (bIdx + 3 >= bboxes.size || kIdx + 9 >= kps.size) continue

                                val cell = idx / numAnchors
                                val cx = (cell % gridW) * stride.toFloat()
                                val cy = (cell / gridW) * stride.toFloat()

                                val x1 = ((cx - bboxes[bIdx] * stride) * invScale).coerceIn(0f, bitmap.width.toFloat())
                                val y1 = ((cy - bboxes[bIdx + 1] * stride) * invScale).coerceIn(0f, bitmap.height.toFloat())
                                val x2 = ((cx + bboxes[bIdx + 2] * stride) * invScale).coerceIn(0f, bitmap.width.toFloat())
                                val y2 = ((cy + bboxes[bIdx + 3] * stride) * invScale).coerceIn(0f, bitmap.height.toFloat())
                                if (x2 - x1 < 12f || y2 - y1 < 12f) continue

                                val rawPts = Array(5) { p ->
                                    floatArrayOf(
                                        ((cx + kps[kIdx + p * 2] * stride) * invScale).coerceIn(0f, bitmap.width.toFloat()),
                                        ((cy + kps[kIdx + p * 2 + 1] * stride) * invScale).coerceIn(0f, bitmap.height.toFloat())
                                    )
                                }

                                val eyeL = if (rawPts[0][0] <= rawPts[1][0]) rawPts[0] else rawPts[1]
                                val eyeR = if (rawPts[0][0] <= rawPts[1][0]) rawPts[1] else rawPts[0]
                                val mouthL = if (rawPts[3][0] <= rawPts[4][0]) rawPts[3] else rawPts[4]
                                val mouthR = if (rawPts[3][0] <= rawPts[4][0]) rawPts[4] else rawPts[3]

                                val orderedPts = arrayOf(eyeL, eyeR, rawPts[2], mouthL, mouthR)
                                candidates.add(Candidate(score, RectF(x1, y1, x2, y2), orderedPts))
                            }
                        }

                        val kept = applyNms(candidates, nmsThreshold)
                        kept.map { cand ->
                            DetectedFaceLandmarks(
                                points5 = cand.kps,
                                innerMouthPolygon = null,
                                faceOvalPolygon = null,
                                boundingBox = cand.box,
                                boundingBoxArea = cand.box.width() * cand.box.height(),
                                sourceTag = "SCRFD Neural"
                            )
                        }.sortedByDescending { it.boundingBoxArea }
                    }
                }
            } catch (_: Throwable) {
                emptyList()
            } finally {
                if (letterbox != null && !letterbox.isRecycled) letterbox.recycle()
            }
        }
    }

    private fun applyNms(candidates: List<Candidate>, iouThresh: Float): List<Candidate> {
        val sorted = candidates.sortedByDescending { it.score }
        val kept = mutableListOf<Candidate>()
        for (cand in sorted) {
            var suppressed = false
            for (k in kept) {
                if (computeIou(cand.box, k.box) > iouThresh) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) kept.add(cand)
        }
        return kept
    }

    private fun computeIou(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        val areaA = max(0f, a.width()) * max(0f, a.height())
        val areaB = max(0f, b.width()) * max(0f, b.height())
        val union = areaA + areaB - interArea
        return if (union > 1e-6f) interArea / union else 0f
    }
}
