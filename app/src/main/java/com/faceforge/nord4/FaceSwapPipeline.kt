package com.faceforge.nord4

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class SwapConfig(
    val useGfpganHd: Boolean = true,
    val gfpganStrength: Float = 0.80f,
    val skinToneStrength: Float = 0.80f,
    val lightingStrength: Float = 0.50f,
    val preserveInnerMouth: Boolean = true,
    val maskInset: Float = 0.94f,
    val edgeFeatherPx: Float = 22f,
    val sharpenStrength: Float = 0.18f,
    val swapOpacity: Float = 1.0f
)

enum class SwapPreset(val label: String, val config: SwapConfig) {
    NATURAL(
        "Natural",
        SwapConfig(
            useGfpganHd = true,
            gfpganStrength = 0.72f,
            skinToneStrength = 0.82f,
            lightingStrength = 0.55f,
            preserveInnerMouth = true,
            maskInset = 0.93f,
            edgeFeatherPx = 24f,
            sharpenStrength = 0.15f,
            swapOpacity = 1.0f
        )
    ),
    STUDIO_HD(
        "Studio HD",
        SwapConfig(
            useGfpganHd = true,
            gfpganStrength = 0.92f,
            skinToneStrength = 0.78f,
            lightingStrength = 0.45f,
            preserveInnerMouth = true,
            maskInset = 0.95f,
            edgeFeatherPx = 20f,
            sharpenStrength = 0.25f,
            swapOpacity = 1.0f
        )
    ),
    ANIME_3D(
        "Anime / 3D",
        SwapConfig(
            useGfpganHd = true,
            gfpganStrength = 0.65f,
            skinToneStrength = 0.60f,
            lightingStrength = 0.30f,
            preserveInnerMouth = false,
            maskInset = 0.90f,
            edgeFeatherPx = 26f,
            sharpenStrength = 0.12f,
            swapOpacity = 0.96f
        )
    ),
    FAST_RAW(
        "Fast Raw",
        SwapConfig(
            useGfpganHd = false,
            gfpganStrength = 0.0f,
            skinToneStrength = 0.80f,
            lightingStrength = 0.50f,
            preserveInnerMouth = true,
            maskInset = 0.94f,
            edgeFeatherPx = 22f,
            sharpenStrength = 0.18f,
            swapOpacity = 1.0f
        )
    )
}

data class ExtractedIdentityResult(
    val meanEmbedding: FloatArray,
    val validFaceCount: Int,
    val avatarBase64: String?
)

class FaceSwapPipeline(private val context: Context) {

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val pipelineMutex = Mutex()
    private val sessionLock = Any()

    private var arcfaceSession: OrtSession? = null
    private var inswapperSession: OrtSession? = null
    private var gfpganSession: OrtSession? = null
    @Volatile
    private var cachedEmap: FloatArray? = null

    val scrfdDetector: ScrfdDetector = ScrfdDetector(context)

    private fun getEmapMatrix(): FloatArray {
        cachedEmap?.let { return it }
        synchronized(sessionLock) {
            cachedEmap?.let { return it }
            val bytes = try {
                context.assets.open("emap.bin").use { it.readBytes() }
            } catch (e: Exception) {
                throw IllegalStateException("Missing emap.bin in APK assets. Rebuild with scripts/extract_emap.py.", e)
            }
            require(bytes.size == 512 * 512 * 4) {
                "Invalid emap.bin size: ${bytes.size} bytes (expected 1,048,576)"
            }
            val out = FloatArray(512 * 512)
            ByteBuffer.wrap(bytes)
                .order(ByteOrder.LITTLE_ENDIAN)
                .asFloatBuffer()
                .get(out)
            cachedEmap = out
            return out
        }
    }

    /**
     * Stable 4-thread ARM64 CPU session with low native RAM footprint.
     * Avoids XNNPACK SIGSEGV crashes on dynamic/GAN graphs and prevents arena RAM hoarding.
     */
    private fun createSafeCpuSession(modelPath: String): OrtSession {
        return OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(4)
            opts.setInterOpNumThreads(1)
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
            opts.setCPUArenaAllocator(false)
            opts.setMemoryPatternOptimization(false)
            ortEnv.createSession(modelPath, opts)
        }
    }

    private fun closeSessionSafely(session: OrtSession?) {
        try {
            session?.close()
        } catch (_: Throwable) {
        }
    }

    private fun releaseHeavySessionsExcept(keep: String) {
        if (keep != "arcface" && arcfaceSession != null) {
            closeSessionSafely(arcfaceSession)
            arcfaceSession = null
        }
        if (keep != "inswapper" && inswapperSession != null) {
            closeSessionSafely(inswapperSession)
            inswapperSession = null
        }
        if (keep != "gfpgan" && gfpganSession != null) {
            closeSessionSafely(gfpganSession)
            gfpganSession = null
        }
        if (keep != "scrfd") {
            scrfdDetector.close()
        }
    }

    private fun ensureArcFaceSessionLocked(): OrtSession {
        releaseHeavySessionsExcept(keep = "arcface")
        arcfaceSession?.let { return it }
        val file = ModelDownloadManager.getModelFile(context, "w600k_r50.onnx")
        require(file.exists() && file.length() > 100_000_000L) {
            "Missing w600k_r50.onnx. Download models in the Models tab first."
        }
        return createSafeCpuSession(file.absolutePath).also { arcfaceSession = it }
    }

    private fun ensureInSwapperSessionLocked(): OrtSession {
        releaseHeavySessionsExcept(keep = "inswapper")
        inswapperSession?.let { return it }
        val file = ModelDownloadManager.getModelFile(context, "inswapper_128.onnx")
        require(file.exists() && file.length() > 300_000_000L) {
            "Missing inswapper_128.onnx. Download models in the Models tab first."
        }
        return createSafeCpuSession(file.absolutePath).also { inswapperSession = it }
    }

    private fun ensureGfpganSessionLocked(): OrtSession? {
        releaseHeavySessionsExcept(keep = "gfpgan")
        gfpganSession?.let { return it }
        val file = ModelDownloadManager.getModelFile(context, "GFPGANv1.4.onnx")
        if (!file.exists() || file.length() <= 300_000_000L) return null
        return try {
            createSafeCpuSession(file.absolutePath).also { gfpganSession = it }
        } catch (_: Throwable) {
            null
        }
    }

    fun invalidateSession(modelId: String) {
        synchronized(sessionLock) {
            when (modelId) {
                "arcface" -> {
                    closeSessionSafely(arcfaceSession)
                    arcfaceSession = null
                }
                "inswapper" -> {
                    closeSessionSafely(inswapperSession)
                    inswapperSession = null
                }
                "gfpgan" -> {
                    closeSessionSafely(gfpganSession)
                    gfpganSession = null
                }
                "scrfd" -> {
                    scrfdDetector.close()
                }
            }
        }
    }

    fun close() {
        synchronized(sessionLock) {
            closeSessionSafely(arcfaceSession)
            closeSessionSafely(inswapperSession)
            closeSessionSafely(gfpganSession)
            scrfdDetector.close()
            arcfaceSession = null
            inswapperSession = null
            gfpganSession = null
        }
    }

    private suspend fun postStatus(callback: (String) -> Unit, message: String) {
        withContext(Dispatchers.Main.immediate) {
            callback(message)
        }
    }

    private fun allocateDirectFloatBuffer(numFloats: Int): FloatBuffer {
        return ByteBuffer
            .allocateDirect(numFloats * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
    }

    private fun safeToByte(value0To255: Float): Int {
        if (value0To255.isNaN() || value0To255.isInfinite()) return 0
        return value0To255.coerceIn(0f, 255f).roundToInt()
    }

    /**
     * Strict RGB NCHW direct native ByteBuffer conversion (NO BGR).
     */
    private fun bitmapToRgbNchwDirectBuffer(
        bitmap: Bitmap,
        width: Int,
        height: Int,
        normalizeMinusOneToOne: Boolean
    ): FloatBuffer {
        val planeSize = width * height
        val directBuf = allocateDirectFloatBuffer(3 * planeSize)
        val pixels = IntArray(planeSize)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)

        for (i in 0 until planeSize) {
            val r = (pixels[i] shr 16) and 0xFF
            directBuf.put(i, if (normalizeMinusOneToOne) (r - 127.5f) / 127.5f else r / 255.0f)
        }
        val gOffset = planeSize
        for (i in 0 until planeSize) {
            val g = (pixels[i] shr 8) and 0xFF
            directBuf.put(gOffset + i, if (normalizeMinusOneToOne) (g - 127.5f) / 127.5f else g / 255.0f)
        }
        val bOffset = 2 * planeSize
        for (i in 0 until planeSize) {
            val b = pixels[i] and 0xFF
            directBuf.put(bOffset + i, if (normalizeMinusOneToOne) (b - 127.5f) / 127.5f else b / 255.0f)
        }

        directBuf.rewind()
        return directBuf
    }

    private fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) {
            if (!v.isNaN() && !v.isInfinite()) {
                sumSq += (v * v).toDouble()
            }
        }
        val norm = sqrt(sumSq).toFloat().coerceAtLeast(1e-10f)
        return FloatArray(vec.size) { idx ->
            val v = vec[idx]
            if (v.isNaN() || v.isInfinite()) 0f else v / norm
        }
    }

    fun transformEmbeddingWithEmap(meanArcFaceEmbedding: FloatArray): FloatArray {
        val normInput = l2Normalize(meanArcFaceEmbedding)
        val projected = FloatArray(512)
        val emap = getEmapMatrix()
        for (col in 0 until 512) {
            var acc = 0.0f
            for (row in 0 until 512) {
                acc += normInput[row] * emap[row * 512 + col]
            }
            projected[col] = acc
        }
        return l2Normalize(projected)
    }

    fun extractArcFaceEmbedding(aligned112: Bitmap): FloatArray {
        return synchronized(sessionLock) {
            val session = ensureArcFaceSessionLocked()
            val inputBuffer = bitmapToRgbNchwDirectBuffer(aligned112, 112, 112, normalizeMinusOneToOne = true)
            val inputName = session.inputNames.first()
            val shape = longArrayOf(1L, 3L, 112L, 112L)

            OnnxTensor.createTensor(ortEnv, inputBuffer, shape).use { inputTensor ->
                session.run(mapOf(inputName to inputTensor)).use { result ->
                    val outTensor = result[0] as OnnxTensor
                    val fb = outTensor.floatBuffer
                        ?: throw IllegalStateException("ArcFace returned non-float output tensor")
                    fb.rewind()
                    require(fb.remaining() >= 512) {
                        "Unexpected ArcFace output size: ${fb.remaining()} floats"
                    }
                    val rawEmbedding = FloatArray(512)
                    fb.get(rawEmbedding)
                    l2Normalize(rawEmbedding)
                }
            }
        }
    }

    suspend fun extractSingleFaceEmbeddingFromManual(
        bitmap: Bitmap,
        manualFace: DetectedFaceLandmarks
    ): Result<ExtractedIdentityResult> = pipelineMutex.withLock {
        withContext(Dispatchers.Default) {
            try {
                require(!bitmap.isRecycled) { "Selected source photo is no longer available." }
                val matrix112 = FaceAligner.estimateSimilarityMatrix(manualFace.points5, FaceAligner.ARCFACE_DST_112)
                val crop112 = FaceAligner.warpFace(bitmap, matrix112, 112)
                try {
                    val emb = extractArcFaceEmbedding(crop112)
                    val avatar = IdentityProfileStore.encodeAvatarThumbnail(crop112)
                    Result.success(ExtractedIdentityResult(emb, 1, avatar))
                } finally {
                    if (!crop112.isRecycled) crop112.recycle()
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                Result.failure(Exception(t.message ?: "Failed to extract pinned source identity", t))
            }
        }
    }

    suspend fun buildMultiPhotoIdentityEmbedding(
        bitmaps: List<Bitmap>,
        onStep: (String) -> Unit
    ): Result<ExtractedIdentityResult> = pipelineMutex.withLock {
        withContext(Dispatchers.Default) {
            try {
                val validEmbeddings = mutableListOf<FloatArray>()
                var firstAvatar: String? = null

                for ((index, bmp) in bitmaps.withIndex()) {
                    if (bmp.isRecycled || bmp.width < 16 || bmp.height < 16) continue
                    postStatus(onStep, "Analyzing source face ${index + 1}/${bitmaps.size} (ML Kit + SCRFD)...")
                    val detected = FaceAligner.detectAllFaces(bmp, scrfdDetector).firstOrNull() ?: continue
                    val matrix112 = FaceAligner.estimateSimilarityMatrix(detected.points5, FaceAligner.ARCFACE_DST_112)
                    val crop112 = FaceAligner.warpFace(bmp, matrix112, 112)
                    try {
                        if (firstAvatar == null) {
                            firstAvatar = IdentityProfileStore.encodeAvatarThumbnail(crop112)
                        }
                        postStatus(onStep, "Extracting 512-D identity ${index + 1}/${bitmaps.size}...")
                        validEmbeddings.add(extractArcFaceEmbedding(crop112))
                    } finally {
                        if (!crop112.isRecycled) crop112.recycle()
                    }
                }

                if (validEmbeddings.isEmpty()) {
                    return@withContext Result.failure(
                        IllegalArgumentException("No face auto-detected in source photo(s). Tap 'Manual 5-Pin Stylized Source' to mark 5 landmarks directly.")
                    )
                }

                val sumVec = FloatArray(512)
                for (emb in validEmbeddings) {
                    for (i in 0 until 512) sumVec[i] += emb[i]
                }
                for (i in 0 until 512) sumVec[i] /= validEmbeddings.size.toFloat()
                Result.success(ExtractedIdentityResult(l2Normalize(sumVec), validEmbeddings.size, firstAvatar))
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                Result.failure(Exception(t.message ?: "Failed to extract source identity", t))
            } finally {
                scrfdDetector.close()
            }
        }
    }

    private fun runInSwapper128(alignedTarget128: Bitmap, meanArcFaceEmbedding: FloatArray): Bitmap {
        return synchronized(sessionLock) {
            val session = ensureInSwapperSessionLocked()

            val imgBuffer = bitmapToRgbNchwDirectBuffer(alignedTarget128, 128, 128, normalizeMinusOneToOne = false)
            val latent512 = transformEmbeddingWithEmap(meanArcFaceEmbedding)
            val embBuffer = allocateDirectFloatBuffer(512).apply {
                put(latent512)
                rewind()
            }

            var imageInputName = "target"
            var embInputName = "source"
            for ((name, nodeInfo) in session.inputInfo) {
                val tensorInfo = nodeInfo.info as? TensorInfo
                val dims = tensorInfo?.shape
                if (dims != null && dims.size == 4) {
                    imageInputName = name
                } else if (dims != null && dims.size == 2) {
                    embInputName = name
                }
            }

            OnnxTensor.createTensor(ortEnv, imgBuffer, longArrayOf(1L, 3L, 128L, 128L)).use { imgTensor ->
                OnnxTensor.createTensor(ortEnv, embBuffer, longArrayOf(1L, 512L)).use { embTensor ->
                    session.run(mapOf(imageInputName to imgTensor, embInputName to embTensor)).use { results ->
                        val outTensor = results[0] as OnnxTensor
                        val outBuf = outTensor.floatBuffer
                            ?: throw IllegalStateException("InSwapper returned non-float output tensor")
                        outBuf.rewind()
                        val planeSize = 128 * 128
                        require(outBuf.remaining() >= 3 * planeSize) {
                            "Unexpected InSwapper output size: ${outBuf.remaining()} floats"
                        }
                        val outFloats = FloatArray(3 * planeSize)
                        outBuf.get(outFloats)

                        val outPixels = IntArray(planeSize)
                        for (i in 0 until planeSize) {
                            val r = safeToByte(outFloats[i] * 255.0f)
                            val g = safeToByte(outFloats[planeSize + i] * 255.0f)
                            val b = safeToByte(outFloats[2 * planeSize + i] * 255.0f)
                            outPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                        }
                        Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888).apply {
                            setPixels(outPixels, 0, 128, 0, 0, 128, 128)
                        }
                    }
                }
            }
        }
    }

    private fun runGfpgan512WithFallback(bicubicUpscaled512: Bitmap): Bitmap {
        return synchronized(sessionLock) {
            val session = ensureGfpganSessionLocked()
                ?: return@synchronized bicubicUpscaled512.copy(Bitmap.Config.ARGB_8888, true)
            try {
                val inputBuffer = bitmapToRgbNchwDirectBuffer(bicubicUpscaled512, 512, 512, normalizeMinusOneToOne = true)
                val inputName = session.inputNames.first()
                OnnxTensor.createTensor(ortEnv, inputBuffer, longArrayOf(1L, 3L, 512L, 512L)).use { inputTensor ->
                    session.run(mapOf(inputName to inputTensor)).use { results ->
                        val outTensor = results[0] as OnnxTensor
                        val outBuf = outTensor.floatBuffer
                            ?: return@synchronized bicubicUpscaled512.copy(Bitmap.Config.ARGB_8888, true)
                        outBuf.rewind()
                        val planeSize = 512 * 512
                        if (outBuf.remaining() < 3 * planeSize) {
                            return@synchronized bicubicUpscaled512.copy(Bitmap.Config.ARGB_8888, true)
                        }
                        val outFloats = FloatArray(3 * planeSize)
                        outBuf.get(outFloats)

                        for (v in outFloats) {
                            if (v.isNaN() || v.isInfinite()) {
                                return@synchronized bicubicUpscaled512.copy(Bitmap.Config.ARGB_8888, true)
                            }
                        }

                        val outPixels = IntArray(planeSize)
                        for (i in 0 until planeSize) {
                            val r = safeToByte((outFloats[i] + 1.0f) * 127.5f)
                            val g = safeToByte((outFloats[planeSize + i] + 1.0f) * 127.5f)
                            val b = safeToByte((outFloats[2 * planeSize + i] + 1.0f) * 127.5f)
                            outPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                        }
                        Bitmap.createBitmap(512, 512, Bitmap.Config.ARGB_8888).apply {
                            setPixels(outPixels, 0, 512, 0, 0, 512, 512)
                        }
                    }
                }
            } catch (_: Throwable) {
                bicubicUpscaled512.copy(Bitmap.Config.ARGB_8888, true)
            }
        }
    }

    suspend fun executeSwap(
        meanSourceEmbedding: FloatArray,
        targetBitmap: Bitmap,
        selectedTargetFace: DetectedFaceLandmarks?,
        config: SwapConfig,
        onStatus: (String) -> Unit
    ): Result<Bitmap> = pipelineMutex.withLock {
        withContext(Dispatchers.Default) {
            val tempBitmaps = LinkedHashSet<Bitmap>()
            fun track(bmp: Bitmap): Bitmap {
                tempBitmaps.add(bmp)
                return bmp
            }

            try {
                require(!targetBitmap.isRecycled) { "Target image is no longer available." }
                val t0 = System.currentTimeMillis()

                val targetFace = selectedTargetFace ?: run {
                    postStatus(onStatus, "Running hybrid ML Kit + SCRFD detection...")
                    FaceAligner.detectAllFaces(targetBitmap, scrfdDetector).firstOrNull()
                } ?: return@withContext Result.failure(
                    IllegalArgumentException("Face not auto-detected. Use Manual 5-Pin mode to mark eyes, nose & mouth.")
                )

                postStatus(onStatus, "Aligning target crop (${targetFace.sourceTag})...")
                val matrix128 = FaceAligner.estimateSimilarityMatrix(targetFace.points5, FaceAligner.INSWAPPER_DST_128)
                val matrix512 = FaceAligner.estimateSimilarityMatrix(targetFace.points5, FaceAligner.GFPGAN_DST_512)

                val alignedTarget128 = track(FaceAligner.warpFace(targetBitmap, matrix128, 128))
                val alignedTarget512 = track(FaceAligner.warpFace(targetBitmap, matrix512, 512))

                postStatus(onStatus, "Generating neural swap (128x128 RGB + emap.bin)...")
                val swapped128 = track(runInSwapper128(alignedTarget128, meanSourceEmbedding))
                val upscaled512 = track(Bitmap.createScaledBitmap(swapped128, 512, 512, true))

                val detailed512: Bitmap = if (config.useGfpganHd && config.gfpganStrength > 0.01f) {
                    postStatus(onStatus, "Restoring 512x512 HD details with GFPGANv1.4...")
                    val gfpganRaw512 = track(runGfpgan512WithFallback(upscaled512))
                    track(FaceAligner.blendBitmaps512(upscaled512, gfpganRaw512, config.gfpganStrength))
                } else {
                    upscaled512
                }

                postStatus(onStatus, "Transferring YCbCr skin tone & directional lighting...")
                val toneMatched512 = track(
                    FaceAligner.matchColorAndLighting512(
                        swapped512 = detailed512,
                        targetAligned512 = alignedTarget512,
                        skinToneStrength = config.skinToneStrength,
                        lightingStrength = config.lightingStrength
                    )
                )

                val mouthFixed512: Bitmap = if (config.preserveInnerMouth) {
                    postStatus(onStatus, "Restoring target teeth & tongue inside lips...")
                    track(
                        FaceAligner.restoreTargetInnerMouth512(
                            swapped512 = toneMatched512,
                            targetAligned512 = alignedTarget512,
                            forwardMatrix512 = matrix512,
                            innerMouthPolygon = targetFace.innerMouthPolygon
                        )
                    )
                } else {
                    toneMatched512
                }

                val sharpened512: Bitmap = if (config.sharpenStrength > 0.02f) {
                    track(FaceAligner.applyMicroSharpen512(mouthFixed512, config.sharpenStrength))
                } else {
                    mouthFixed512
                }

                postStatus(onStatus, "Compositing with contour-adaptive feathered mask...")
                val finalOutput = FaceAligner.featherAndInverseComposite(
                    fullTarget = targetBitmap,
                    swapped512 = sharpened512,
                    forwardMatrix512 = matrix512,
                    faceOvalPolygon = targetFace.faceOvalPolygon,
                    maskInset = config.maskInset,
                    edgeFeatherPx = config.edgeFeatherPx,
                    swapOpacity = config.swapOpacity
                )

                val elapsedSec = (System.currentTimeMillis() - t0) / 1000f
                postStatus(onStatus, String.format(Locale.US, "Complete in %.1fs • Drag divider to compare", elapsedSec))
                Result.success(finalOutput)
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                Result.failure(Exception(t.message ?: "Face swap failed due to low memory or model error", t))
            } finally {
                for (bmp in tempBitmaps) {
                    if (bmp !== targetBitmap && !bmp.isRecycled) {
                        bmp.recycle()
                    }
                }
            }
        }
    }
}
