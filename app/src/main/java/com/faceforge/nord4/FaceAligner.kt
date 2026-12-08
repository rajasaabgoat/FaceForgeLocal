package com.faceforge.nord4

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.net.Uri
import android.os.Build
import androidx.exifinterface.media.ExifInterface
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.tasks.await
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class DetectedFaceLandmarks(
    val points5: Array<FloatArray>,
    val innerMouthPolygon: FloatArray?,
    val faceOvalPolygon: FloatArray?,
    val boundingBox: RectF,
    val boundingBoxArea: Float,
    val sourceTag: String = "ML Kit"
)

object FaceAligner {

    val ARCFACE_DST_112: Array<FloatArray> = arrayOf(
        floatArrayOf(38.2946f, 51.6963f),
        floatArrayOf(73.5318f, 51.5014f),
        floatArrayOf(56.0252f, 71.7366f),
        floatArrayOf(41.5493f, 92.3655f),
        floatArrayOf(70.7299f, 92.2041f)
    )

    val INSWAPPER_DST_128: Array<FloatArray> = arrayOf(
        floatArrayOf(46.2946f, 51.6963f),
        floatArrayOf(81.5318f, 51.5014f),
        floatArrayOf(64.0252f, 71.7366f),
        floatArrayOf(49.5493f, 92.3655f),
        floatArrayOf(78.7299f, 92.2041f)
    )

    val GFPGAN_DST_512: Array<FloatArray> = Array(5) { idx ->
        floatArrayOf(
            INSWAPPER_DST_128[idx][0] * 4.0f,
            INSWAPPER_DST_128[idx][1] * 4.0f
        )
    }

    private val accurateDetector: FaceDetector by lazy {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.05f)
            .build()
        FaceDetection.getClient(options)
    }

    private val multiFaceDetector: FaceDetector by lazy {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.04f)
            .build()
        FaceDetection.getClient(options)
    }

    /**
     * Crash-safe EXIF-corrected software ARGB_8888 bitmap loader.
     * Uses ImageDecoder on API 28+ (handles HEIC, AVIF, WebP, PNG, 10-bit HDR, and EXIF automatically
     * while downscaling during decode), with a safe BitmapFactory + ExifInterface fallback.
     */
    fun loadExifCorrectedBitmap(context: Context, uri: Uri, maxDimension: Int = 1600): Bitmap? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            try {
                val source = ImageDecoder.createSource(context.contentResolver, uri)
                val decoded = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = true
                    val w = info.size.width
                    val h = info.size.height
                    val maxSide = max(w, h)
                    if (maxSide > maxDimension && maxSide > 0) {
                        val scale = maxDimension.toFloat() / maxSide.toFloat()
                        decoder.setTargetSize(
                            (w * scale).roundToInt().coerceAtLeast(1),
                            (h * scale).roundToInt().coerceAtLeast(1)
                        )
                    }
                }
                return ensureMutableArgb8888(decoded)
            } catch (_: Throwable) {
                // Fall through to BitmapFactory fallback
            }
        }

        return try {
            val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, boundsOpts)
            }
            if (boundsOpts.outWidth <= 0 || boundsOpts.outHeight <= 0) return null

            var sampleSize = 1
            while (max(boundsOpts.outWidth / sampleSize, boundsOpts.outHeight / sampleSize) > maxDimension) {
                sampleSize *= 2
            }

            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inMutable = true
            }

            val rawBitmap = context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            } ?: return null

            if (rawBitmap.width <= 0 || rawBitmap.height <= 0) {
                if (!rawBitmap.isRecycled) rawBitmap.recycle()
                return null
            }

            val exifOrientation = try {
                context.contentResolver.openInputStream(uri)?.use { stream ->
                    ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )
                } ?: ExifInterface.ORIENTATION_NORMAL
            } catch (_: Throwable) {
                ExifInterface.ORIENTATION_NORMAL
            }

            val matrix = Matrix()
            val curMax = max(rawBitmap.width, rawBitmap.height)
            if (curMax > maxDimension) {
                val s = maxDimension.toFloat() / curMax.toFloat()
                matrix.postScale(s, s)
            }
            when (exifOrientation) {
                ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
                ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
                ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
                ExifInterface.ORIENTATION_TRANSPOSE -> {
                    matrix.postRotate(90f)
                    matrix.preScale(-1f, 1f)
                }
                ExifInterface.ORIENTATION_TRANSVERSE -> {
                    matrix.postRotate(270f)
                    matrix.preScale(-1f, 1f)
                }
            }

            val transformed = if (!matrix.isIdentity) {
                val rotated = Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true)
                if (rotated !== rawBitmap && !rawBitmap.isRecycled) rawBitmap.recycle()
                rotated
            } else {
                rawBitmap
            }

            ensureMutableArgb8888(transformed)
        } catch (_: Throwable) {
            null
        }
    }

    private fun ensureMutableArgb8888(bitmap: Bitmap): Bitmap? {
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) return null
        return if (bitmap.config != Bitmap.Config.ARGB_8888 || !bitmap.isMutable) {
            val copy = bitmap.copy(Bitmap.Config.ARGB_8888, true)
            if (copy !== bitmap && !bitmap.isRecycled) bitmap.recycle()
            copy
        } else {
            bitmap
        }
    }

    fun createFromManualPoints(points5: List<Pair<Float, Float>>): DetectedFaceLandmarks {
        require(points5.size == 5) { "Exactly 5 points required" }
        val eyeL = if (points5[0].first <= points5[1].first) points5[0] else points5[1]
        val eyeR = if (points5[0].first <= points5[1].first) points5[1] else points5[0]
        val nose = points5[2]
        val mouthL = if (points5[3].first <= points5[4].first) points5[3] else points5[4]
        val mouthR = if (points5[3].first <= points5[4].first) points5[4] else points5[3]

        val arr = arrayOf(
            floatArrayOf(eyeL.first, eyeL.second),
            floatArrayOf(eyeR.first, eyeR.second),
            floatArrayOf(nose.first, nose.second),
            floatArrayOf(mouthL.first, mouthL.second),
            floatArrayOf(mouthR.first, mouthR.second)
        )

        val eyeDist = hypot((eyeR.first - eyeL.first).toDouble(), (eyeR.second - eyeL.second).toDouble()).toFloat().coerceAtLeast(20f)
        val cx = nose.first
        val cy = nose.second
        val box = RectF(cx - eyeDist * 1.45f, cy - eyeDist * 1.65f, cx + eyeDist * 1.45f, cy + eyeDist * 1.65f)
        return DetectedFaceLandmarks(
            points5 = arr,
            innerMouthPolygon = null,
            faceOvalPolygon = null,
            boundingBox = box,
            boundingBoxArea = box.width() * box.height(),
            sourceTag = "Manual 5-Pin"
        )
    }

    suspend fun detectAllFaces(bitmap: Bitmap, scrfd: ScrfdDetector? = null): List<DetectedFaceLandmarks> {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) return emptyList()

        val merged = mutableListOf<DetectedFaceLandmarks>()

        val mlPrimary = runMlKitPass(bitmap, accurateDetector, 0f, 0f, 1f)
        merged.addAll(mlPrimary)

        val mlMulti = runMlKitPass(bitmap, multiFaceDetector, 0f, 0f, 1f)
        mergeNonOverlapping(merged, mlMulti)

        if (scrfd != null) {
            val scrfdFaces = scrfd.detect(bitmap, scoreThreshold = 0.40f)
            if (scrfdFaces.isNotEmpty()) {
                mergeNonOverlapping(merged, scrfdFaces)
            } else if (merged.isEmpty()) {
                val stylizedFaces = scrfd.detect(bitmap, scoreThreshold = 0.23f)
                mergeNonOverlapping(merged, stylizedFaces)
            }
        }

        if (merged.isNotEmpty()) {
            return merged.sortedByDescending { it.boundingBoxArea }
        }

        val maxSide = max(bitmap.width, bitmap.height).toFloat()
        val scale = if (maxSide > 1024f) 1024f / maxSide else 1f
        val scaledW = (bitmap.width * scale).roundToInt().coerceAtLeast(64)
        val scaledH = (bitmap.height * scale).roundToInt().coerceAtLeast(64)
        val padX = (scaledW * 0.25f).roundToInt()
        val padY = (scaledH * 0.25f).roundToInt()

        var proxy: Bitmap? = null
        return try {
            proxy = Bitmap.createBitmap(scaledW + padX * 2, scaledH + padY * 2, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(proxy)
            canvas.drawColor(Color.rgb(128, 128, 128))
            val contrast = 1.24f
            val translate = (-0.5f * contrast + 0.5f) * 255f
            val cm = ColorMatrix(
                floatArrayOf(
                    contrast, 0f, 0f, 0f, translate,
                    0f, contrast, 0f, 0f, translate,
                    0f, 0f, contrast, 0f, translate,
                    0f, 0f, 0f, 1f, 0f
                )
            )
            val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
                colorFilter = ColorMatrixColorFilter(cm)
            }
            canvas.drawBitmap(
                bitmap,
                null,
                RectF(padX.toFloat(), padY.toFloat(), (padX + scaledW).toFloat(), (padY + scaledH).toFloat()),
                paint
            )
            runMlKitPass(proxy, accurateDetector, padX.toFloat(), padY.toFloat(), scale)
                .sortedByDescending { it.boundingBoxArea }
        } catch (ce: CancellationException) {
            throw ce
        } catch (_: Throwable) {
            emptyList()
        } finally {
            if (proxy != null && !proxy.isRecycled) proxy.recycle()
        }
    }

    private fun mergeNonOverlapping(
        target: MutableList<DetectedFaceLandmarks>,
        candidates: List<DetectedFaceLandmarks>
    ) {
        for (cand in candidates) {
            val duplicate = target.any { existing ->
                val dist = hypot(
                    (existing.boundingBox.centerX() - cand.boundingBox.centerX()).toDouble(),
                    (existing.boundingBox.centerY() - cand.boundingBox.centerY()).toDouble()
                )
                RectF.intersects(existing.boundingBox, cand.boundingBox) &&
                    dist < max(existing.boundingBox.width(), cand.boundingBox.width()) * 0.45
            }
            if (!duplicate) target.add(cand)
        }
    }

    private suspend fun runMlKitPass(
        bitmap: Bitmap,
        detector: FaceDetector,
        padX: Float,
        padY: Float,
        scale: Float
    ): List<DetectedFaceLandmarks> {
        if (bitmap.isRecycled || bitmap.width < 16 || bitmap.height < 16) return emptyList()
        val faces: List<Face> = try {
            val image = InputImage.fromBitmap(bitmap, 0)
            detector.process(image).await()
        } catch (ce: CancellationException) {
            throw ce
        } catch (_: Throwable) {
            return emptyList()
        }
        if (faces.isEmpty()) return emptyList()

        val invScale = 1f / scale
        fun mapX(x: Float) = (x - padX) * invScale
        fun mapY(y: Float) = (y - padY) * invScale

        val results = mutableListOf<DetectedFaceLandmarks>()
        for (face: Face in faces) {
            val box = face.boundingBox
            if (box.width() < 16 || box.height() < 16) continue

            val mappedBox = RectF(
                mapX(box.left.toFloat()),
                mapY(box.top.toFloat()),
                mapX(box.right.toFloat()),
                mapY(box.bottom.toFloat())
            )
            var estimated = false

            fun contourCenter(contourType: Int): Pair<Float, Float>? {
                val pts = face.getContour(contourType)?.points
                if (pts.isNullOrEmpty()) return null
                var sx = 0f; var sy = 0f
                for (p in pts) { sx += p.x; sy += p.y }
                return Pair(sx / pts.size, sy / pts.size)
            }

            fun getPointOrFallback(lmType: Int, cType: Int?, relX: Float, relY: Float): Pair<Float, Float> {
                face.getLandmark(lmType)?.position?.let { return Pair(mapX(it.x), mapY(it.y)) }
                if (cType != null) {
                    contourCenter(cType)?.let {
                        estimated = true
                        return Pair(mapX(it.first), mapY(it.second))
                    }
                }
                estimated = true
                return Pair(mappedBox.left + mappedBox.width() * relX, mappedBox.top + mappedBox.height() * relY)
            }

            val rawRightEye = getPointOrFallback(FaceLandmark.RIGHT_EYE, FaceContour.RIGHT_EYE, 0.31f, 0.38f)
            val rawLeftEye = getPointOrFallback(FaceLandmark.LEFT_EYE, FaceContour.LEFT_EYE, 0.69f, 0.38f)
            val noseBase = getPointOrFallback(FaceLandmark.NOSE_BASE, FaceContour.NOSE_BOTTOM, 0.50f, 0.57f)

            val upperLipPts = face.getContour(FaceContour.UPPER_LIP_TOP)?.points
            val rawMouthRight = face.getLandmark(FaceLandmark.MOUTH_RIGHT)?.position?.let {
                Pair(mapX(it.x), mapY(it.y))
            } ?: upperLipPts?.firstOrNull()?.let {
                estimated = true
                Pair(mapX(it.x), mapY(it.y))
            } ?: run {
                estimated = true
                Pair(mappedBox.left + mappedBox.width() * 0.35f, mappedBox.top + mappedBox.height() * 0.75f)
            }

            val rawMouthLeft = face.getLandmark(FaceLandmark.MOUTH_LEFT)?.position?.let {
                Pair(mapX(it.x), mapY(it.y))
            } ?: upperLipPts?.lastOrNull()?.let {
                estimated = true
                Pair(mapX(it.x), mapY(it.y))
            } ?: run {
                estimated = true
                Pair(mappedBox.left + mappedBox.width() * 0.65f, mappedBox.top + mappedBox.height() * 0.75f)
            }

            val eyeViewerLeft = if (rawRightEye.first <= rawLeftEye.first) rawRightEye else rawLeftEye
            val eyeViewerRight = if (rawRightEye.first <= rawLeftEye.first) rawLeftEye else rawRightEye
            val mouthViewerLeft = if (rawMouthRight.first <= rawMouthLeft.first) rawMouthRight else rawMouthLeft
            val mouthViewerRight = if (rawMouthRight.first <= rawMouthLeft.first) rawMouthLeft else rawMouthRight

            val pts5 = arrayOf(
                floatArrayOf(eyeViewerLeft.first, eyeViewerLeft.second),
                floatArrayOf(eyeViewerRight.first, eyeViewerRight.second),
                floatArrayOf(noseBase.first, noseBase.second),
                floatArrayOf(mouthViewerLeft.first, mouthViewerLeft.second),
                floatArrayOf(mouthViewerRight.first, mouthViewerRight.second)
            )

            val upperLipBottom = face.getContour(FaceContour.UPPER_LIP_BOTTOM)?.points
            val lowerLipTop = face.getContour(FaceContour.LOWER_LIP_TOP)?.points
            val innerMouthPoly: FloatArray? = if (!upperLipBottom.isNullOrEmpty() && !lowerLipTop.isNullOrEmpty()) {
                val combined = upperLipBottom + lowerLipTop.reversed()
                FloatArray(combined.size * 2).apply {
                    for (i in combined.indices) {
                        this[i * 2] = mapX(combined[i].x)
                        this[i * 2 + 1] = mapY(combined[i].y)
                    }
                }
            } else null

            val faceContourPts = face.getContour(FaceContour.FACE)?.points
            val faceOvalPoly: FloatArray? = if (!faceContourPts.isNullOrEmpty() && faceContourPts.size >= 16) {
                FloatArray(faceContourPts.size * 2).apply {
                    for (i in faceContourPts.indices) {
                        this[i * 2] = mapX(faceContourPts[i].x)
                        this[i * 2 + 1] = mapY(faceContourPts[i].y)
                    }
                }
            } else null

            results.add(
                DetectedFaceLandmarks(
                    points5 = pts5,
                    innerMouthPolygon = innerMouthPoly,
                    faceOvalPolygon = faceOvalPoly,
                    boundingBox = mappedBox,
                    boundingBoxArea = mappedBox.width() * mappedBox.height(),
                    sourceTag = if (estimated) "ML Kit (Est)" else "ML Kit Contour"
                )
            )
        }
        return results
    }

    fun estimateSimilarityMatrix(src: Array<FloatArray>, dst: Array<FloatArray>): Matrix {
        val n = 5
        var srcMeanX = 0f; var srcMeanY = 0f
        var dstMeanX = 0f; var dstMeanY = 0f
        for (i in 0 until n) {
            srcMeanX += src[i][0]; srcMeanY += src[i][1]
            dstMeanX += dst[i][0]; dstMeanY += dst[i][1]
        }
        srcMeanX /= n; srcMeanY /= n
        dstMeanX /= n; dstMeanY /= n

        var srcVar = 0.0
        var covXX = 0.0; var covXY = 0.0; var covYX = 0.0; var covYY = 0.0
        for (i in 0 until n) {
            val sx = (src[i][0] - srcMeanX).toDouble()
            val sy = (src[i][1] - srcMeanY).toDouble()
            val dx = (dst[i][0] - dstMeanX).toDouble()
            val dy = (dst[i][1] - dstMeanY).toDouble()
            srcVar += sx * sx + sy * sy
            covXX += dx * sx; covXY += dx * sy
            covYX += dy * sx; covYY += dy * sy
        }

        val a = covXX + covYY
        val b = covYX - covXY
        val norm = hypot(a, b)
        val cosTheta = if (norm > 1e-8) a / norm else 1.0
        val sinTheta = if (norm > 1e-8) b / norm else 0.0
        val scale = if (srcVar > 1e-8) norm / srcVar else 1.0

        val srCos = (scale * cosTheta).toFloat()
        val srSin = (scale * sinTheta).toFloat()
        val tx = (dstMeanX - (srCos * srcMeanX - srSin * srcMeanY))
        val ty = (dstMeanY - (srSin * srcMeanX + srCos * srcMeanY))

        return Matrix().apply {
            setValues(floatArrayOf(srCos, -srSin, tx, srSin, srCos, ty, 0f, 0f, 1f))
        }
    }

    fun warpFace(source: Bitmap, matrix: Matrix, cropSize: Int): Bitmap {
        require(!source.isRecycled) { "Source bitmap was recycled" }
        val aligned = Bitmap.createBitmap(cropSize, cropSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(aligned)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(source, matrix, paint)
        return aligned
    }

    fun blendBitmaps512(base512: Bitmap, overlay512: Bitmap, overlayWeight: Float): Bitmap {
        val w = overlayWeight.coerceIn(0f, 1f)
        if (w <= 0.01f) return base512.copy(Bitmap.Config.ARGB_8888, true)
        if (w >= 0.99f) return overlay512.copy(Bitmap.Config.ARGB_8888, true)
        val out = base512.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
            alpha = (w * 255f).roundToInt().coerceIn(0, 255)
        }
        canvas.drawBitmap(overlay512, 0f, 0f, paint)
        return out
    }

    fun matchColorAndLighting512(
        swapped512: Bitmap,
        targetAligned512: Bitmap,
        skinToneStrength: Float,
        lightingStrength: Float
    ): Bitmap {
        val colorBlend = skinToneStrength.coerceIn(0f, 1f)
        val lightBlend = lightingStrength.coerceIn(0f, 1f)
        if (colorBlend <= 0.01f && lightBlend <= 0.01f) {
            return swapped512.copy(Bitmap.Config.ARGB_8888, true)
        }

        val width = 512
        val height = 512
        val swapPixels = IntArray(width * height)
        val targetPixels = IntArray(width * height)
        swapped512.getPixels(swapPixels, 0, width, 0, 0, width, height)
        targetAligned512.getPixels(targetPixels, 0, width, 0, 0, width, height)

        var sumSY = 0.0; var sumSCb = 0.0; var sumSCr = 0.0
        var sumTY = 0.0; var sumTCb = 0.0; var sumTCr = 0.0
        var sumSY2 = 0.0; var sumSCb2 = 0.0; var sumSCr2 = 0.0
        var sumTY2 = 0.0; var sumTCb2 = 0.0; var sumTCr2 = 0.0
        var count = 0L

        for (y in 120 until 395) {
            val row = y * width
            for (x in 120 until 392) {
                val sp = swapPixels[row + x]
                val tp = targetPixels[row + x]
                val sr = (sp shr 16) and 0xFF; val sg = (sp shr 8) and 0xFF; val sb = sp and 0xFF
                val tr = (tp shr 16) and 0xFF; val tg = (tp shr 8) and 0xFF; val tb = tp and 0xFF

                val sY = 0.299 * sr + 0.587 * sg + 0.114 * sb
                val tY = 0.299 * tr + 0.587 * tg + 0.114 * tb
                if (sY < 32.0 || sY > 236.0 || tY < 32.0 || tY > 236.0) continue

                val sCb = 128.0 - 0.168736 * sr - 0.331264 * sg + 0.5 * sb
                val sCr = 128.0 + 0.5 * sr - 0.418688 * sg - 0.081312 * sb
                val tCb = 128.0 - 0.168736 * tr - 0.331264 * tg + 0.5 * tb
                val tCr = 128.0 + 0.5 * tr - 0.418688 * tg - 0.081312 * tb

                sumSY += sY; sumSCb += sCb; sumSCr += sCr
                sumTY += tY; sumTCb += tCb; sumTCr += tCr
                sumSY2 += sY * sY; sumSCb2 += sCb * sCb; sumSCr2 += sCr * sCr
                sumTY2 += tY * tY; sumTCb2 += tCb * tCb; sumTCr2 += tCr * tCr
                count++
            }
        }

        var swapLightPixels: IntArray? = null
        var targetLightPixels: IntArray? = null
        if (lightBlend > 0.01f) {
            var sSmall: Bitmap? = null
            var tSmall: Bitmap? = null
            var sSmooth: Bitmap? = null
            var tSmooth: Bitmap? = null
            try {
                sSmall = Bitmap.createScaledBitmap(swapped512, 12, 12, true)
                tSmall = Bitmap.createScaledBitmap(targetAligned512, 12, 12, true)
                sSmooth = Bitmap.createScaledBitmap(sSmall, 512, 512, true)
                tSmooth = Bitmap.createScaledBitmap(tSmall, 512, 512, true)
                swapLightPixels = IntArray(width * height)
                targetLightPixels = IntArray(width * height)
                sSmooth.getPixels(swapLightPixels, 0, width, 0, 0, width, height)
                tSmooth.getPixels(targetLightPixels, 0, width, 0, 0, width, height)
            } finally {
                if (sSmall != null && sSmall !== swapped512 && !sSmall.isRecycled) sSmall.recycle()
                if (tSmall != null && tSmall !== targetAligned512 && !tSmall.isRecycled) tSmall.recycle()
                if (sSmooth != null && sSmooth !== sSmall && !sSmooth.isRecycled) sSmooth.recycle()
                if (tSmooth != null && tSmooth !== tSmall && !tSmooth.isRecycled) tSmooth.recycle()
            }
        }

        val hasStats = count >= 500L && colorBlend > 0.01f
        val n = max(1L, count).toDouble()
        val mSY = (sumSY / n).toFloat(); val mSCb = (sumSCb / n).toFloat(); val mSCr = (sumSCr / n).toFloat()
        val mTY = (sumTY / n).toFloat(); val mTCb = (sumTCb / n).toFloat(); val mTCr = (sumTCr / n).toFloat()

        val stdSY = sqrt(max(1.0, sumSY2 / n - mSY * mSY)).toFloat()
        val stdSCb = sqrt(max(1.0, sumSCb2 / n - mSCb * mSCb)).toFloat()
        val stdSCr = sqrt(max(1.0, sumSCr2 / n - mSCr * mSCr)).toFloat()
        val stdTY = sqrt(max(1.0, sumTY2 / n - mTY * mTY)).toFloat()
        val stdTCb = sqrt(max(1.0, sumTCb2 / n - mTCb * mTCb)).toFloat()
        val stdTCr = sqrt(max(1.0, sumTCr2 / n - mTCr * mTCr)).toFloat()

        val scY = (stdTY / stdSY).coerceIn(0.76f, 1.32f)
        val scCb = (stdTCb / stdSCb).coerceIn(0.75f, 1.25f)
        val scCr = (stdTCr / stdSCr).coerceIn(0.75f, 1.25f)

        for (i in swapPixels.indices) {
            val p = swapPixels[i]
            val r0 = ((p shr 16) and 0xFF).toFloat()
            val g0 = ((p shr 8) and 0xFF).toFloat()
            val b0 = (p and 0xFF).toFloat()

            var yVal = 0.299f * r0 + 0.587f * g0 + 0.114f * b0
            var cbVal = 128f - 0.168736f * r0 - 0.331264f * g0 + 0.5f * b0
            var crVal = 128f + 0.5f * r0 - 0.418688f * g0 - 0.081312f * b0

            if (hasStats) {
                val ny = ((yVal - mSY) * scY + mTY).coerceIn(0f, 255f)
                val ncb = ((cbVal - mSCb) * scCb + mTCb).coerceIn(0f, 255f)
                val ncr = ((crVal - mSCr) * scCr + mTCr).coerceIn(0f, 255f)
                yVal = yVal * (1f - colorBlend) + ny * colorBlend
                cbVal = cbVal * (1f - colorBlend) + ncb * colorBlend
                crVal = crVal * (1f - colorBlend) + ncr * colorBlend
            }

            if (swapLightPixels != null && targetLightPixels != null) {
                val sl = swapLightPixels[i]
                val tl = targetLightPixels[i]
                val sLum = 0.299f * ((sl shr 16) and 0xFF) + 0.587f * ((sl shr 8) and 0xFF) + 0.114f * (sl and 0xFF)
                val tLum = 0.299f * ((tl shr 16) and 0xFF) + 0.587f * ((tl shr 8) and 0xFF) + 0.114f * (tl and 0xFF)
                val globalRatio = if (mSY > 15f) (mTY / mSY).coerceIn(0.6f, 1.6f) else 1f
                val localRatio = ((tLum + 18f) / (sLum + 18f)) / globalRatio
                val clampedRatio = localRatio.coerceIn(0.74f, 1.32f)
                val appliedFactor = 1f + (clampedRatio - 1f) * lightBlend
                yVal = (yVal * appliedFactor).coerceIn(0f, 255f)
            }

            val outR = (yVal + 1.402f * (crVal - 128f)).roundToInt().coerceIn(0, 255)
            val outG = (yVal - 0.344136f * (cbVal - 128f) - 0.714136f * (crVal - 128f)).roundToInt().coerceIn(0, 255)
            val outB = (yVal + 1.772f * (cbVal - 128f)).roundToInt().coerceIn(0, 255)
            swapPixels[i] = (0xFF shl 24) or (outR shl 16) or (outG shl 8) or outB
        }

        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            setPixels(swapPixels, 0, width, 0, 0, width, height)
        }
    }

    fun applyMicroSharpen512(bitmap: Bitmap, amount: Float): Bitmap {
        val a = amount.coerceIn(0f, 0.8f)
        if (a <= 0.02f) return bitmap.copy(Bitmap.Config.ARGB_8888, true)

        val w = 512
        val h = 512
        val src = IntArray(w * h)
        val dst = IntArray(w * h)
        bitmap.getPixels(src, 0, w, 0, 0, w, h)
        System.arraycopy(src, 0, dst, 0, src.size)

        for (y in 1 until h - 1) {
            val row = y * w
            for (x in 1 until w - 1) {
                val i = row + x
                val c = src[i]
                val u = src[i - w]; val d = src[i + w]
                val l = src[i - 1]; val r = src[i + 1]

                val cr = (c shr 16) and 0xFF; val cg = (c shr 8) and 0xFF; val cb = c and 0xFF
                val avgR = (((u shr 16) and 0xFF) + ((d shr 16) and 0xFF) + ((l shr 16) and 0xFF) + ((r shr 16) and 0xFF)) * 0.25f
                val avgG = (((u shr 8) and 0xFF) + ((d shr 8) and 0xFF) + ((l shr 8) and 0xFF) + ((r shr 8) and 0xFF)) * 0.25f
                val avgB = ((u and 0xFF) + (d and 0xFF) + (l and 0xFF) + (r and 0xFF)) * 0.25f

                val outR = (cr + (cr - avgR) * a).roundToInt().coerceIn(0, 255)
                val outG = (cg + (cg - avgG) * a).roundToInt().coerceIn(0, 255)
                val outB = (cb + (cb - avgB) * a).roundToInt().coerceIn(0, 255)
                dst[i] = (0xFF shl 24) or (outR shl 16) or (outG shl 8) or outB
            }
        }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(dst, 0, w, 0, 0, w, h)
        }
    }

    fun restoreTargetInnerMouth512(
        swapped512: Bitmap,
        targetAligned512: Bitmap,
        forwardMatrix512: Matrix,
        innerMouthPolygon: FloatArray?
    ): Bitmap {
        if (innerMouthPolygon == null || innerMouthPolygon.size < 12) {
            return swapped512.copy(Bitmap.Config.ARGB_8888, true)
        }

        val mapped = FloatArray(innerMouthPolygon.size)
        forwardMatrix512.mapPoints(mapped, innerMouthPolygon)

        var minY = Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE
        var cx = 0f; var cy = 0f
        val nPts = mapped.size / 2
        for (i in 0 until nPts) {
            val px = mapped[i * 2]; val py = mapped[i * 2 + 1]
            cx += px; cy += py
            if (py < minY) minY = py
            if (py > maxY) maxY = py
        }
        cx /= nPts; cy /= nPts

        if (maxY - minY <= 4.5f) {
            return swapped512.copy(Bitmap.Config.ARGB_8888, true)
        }

        val maskBmp = Bitmap.createBitmap(512, 512, Bitmap.Config.ARGB_8888)
        try {
            val maskCanvas = Canvas(maskBmp)
            val featherPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                style = Paint.Style.FILL
                maskFilter = BlurMaskFilter(5.5f, BlurMaskFilter.Blur.NORMAL)
            }

            val path = Path()
            for (i in 0 until nPts) {
                val ix = cx + (mapped[i * 2] - cx) * 0.90f
                val iy = cy + (mapped[i * 2 + 1] - cy) * 0.86f
                if (i == 0) path.moveTo(ix, iy) else path.lineTo(ix, iy)
            }
            path.close()
            maskCanvas.drawPath(path, featherPaint)

            val width = 512; val height = 512
            val swapPixels = IntArray(width * height)
            val targetPixels = IntArray(width * height)
            val maskPixels = IntArray(width * height)

            swapped512.getPixels(swapPixels, 0, width, 0, 0, width, height)
            targetAligned512.getPixels(targetPixels, 0, width, 0, 0, width, height)
            maskBmp.getPixels(maskPixels, 0, width, 0, 0, width, height)

            for (i in swapPixels.indices) {
                val alpha = ((maskPixels[i] ushr 24) and 0xFF) / 255.0f
                if (alpha > 0.01f) {
                    val sp = swapPixels[i]; val tp = targetPixels[i]
                    val outR = (((sp shr 16) and 0xFF) * (1f - alpha) + ((tp shr 16) and 0xFF) * alpha).roundToInt().coerceIn(0, 255)
                    val outG = (((sp shr 8) and 0xFF) * (1f - alpha) + ((tp shr 8) and 0xFF) * alpha).roundToInt().coerceIn(0, 255)
                    val outB = ((sp and 0xFF) * (1f - alpha) + (tp and 0xFF) * alpha).roundToInt().coerceIn(0, 255)
                    swapPixels[i] = (0xFF shl 24) or (outR shl 16) or (outG shl 8) or outB
                }
            }

            return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
                setPixels(swapPixels, 0, width, 0, 0, width, height)
            }
        } finally {
            if (!maskBmp.isRecycled) maskBmp.recycle()
        }
    }

    fun featherAndInverseComposite(
        fullTarget: Bitmap,
        swapped512: Bitmap,
        forwardMatrix512: Matrix,
        faceOvalPolygon: FloatArray?,
        maskInset: Float = 0.94f,
        edgeFeatherPx: Float = 22f,
        swapOpacity: Float = 1.0f
    ): Bitmap {
        require(!fullTarget.isRecycled && !swapped512.isRecycled) { "Target or swapped bitmap was recycled" }
        val masked512 = Bitmap.createBitmap(512, 512, Bitmap.Config.ARGB_8888)
        try {
            val maskCanvas = Canvas(masked512)
            val clampedInset = maskInset.coerceIn(0.75f, 1.05f)
            val blurRadius = edgeFeatherPx.coerceIn(6f, 38f)
            val safeMargin = (blurRadius + 8f).coerceIn(16f, 64f)
            val maxCoord = 512f - safeMargin

            if (faceOvalPolygon != null && faceOvalPolygon.size >= 32) {
                val mapped = FloatArray(faceOvalPolygon.size)
                forwardMatrix512.mapPoints(mapped, faceOvalPolygon)
                val nPts = mapped.size / 2
                var cx = 0f; var cy = 0f
                for (i in 0 until nPts) { cx += mapped[i * 2]; cy += mapped[i * 2 + 1] }
                cx /= nPts; cy /= nPts

                val path = Path()
                for (i in 0 until nPts) {
                    val dy = mapped[i * 2 + 1] - cy
                    val yScale = if (dy < 0f) clampedInset * 0.90f else clampedInset * 0.96f
                    val px = (cx + (mapped[i * 2] - cx) * clampedInset).coerceIn(safeMargin, maxCoord)
                    val py = (cy + dy * yScale).coerceIn(safeMargin, maxCoord)
                    if (i == 0) path.moveTo(px, py) else path.lineTo(px, py)
                }
                path.close()

                val polyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.WHITE
                    style = Paint.Style.FILL
                    maskFilter = BlurMaskFilter(blurRadius, BlurMaskFilter.Blur.NORMAL)
                }
                maskCanvas.drawPath(path, polyPaint)
            } else {
                val innerStop = (0.72f - (blurRadius / 100f)).coerceIn(0.35f, 0.70f)
                val radius = (210f * clampedInset).coerceAtMost(236f)
                val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    shader = RadialGradient(
                        256f,
                        266f,
                        radius,
                        intArrayOf(
                            Color.argb(255, 255, 255, 255),
                            Color.argb(255, 255, 255, 255),
                            Color.argb(175, 255, 255, 255),
                            Color.argb(0, 255, 255, 255)
                        ),
                        floatArrayOf(0.0f, innerStop, (innerStop + 1.0f) * 0.5f, 1.0f),
                        Shader.TileMode.CLAMP
                    )
                }
                maskCanvas.save()
                maskCanvas.scale(0.86f * clampedInset, 0.98f * clampedInset, 256f, 266f)
                maskCanvas.drawOval(RectF(46f, 52f, 466f, 480f), maskPaint)
                maskCanvas.restore()
            }

            val srcInPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
                xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC_IN)
            }
            maskCanvas.drawBitmap(swapped512, 0f, 0f, srcInPaint)

            val inverseMatrix = Matrix()
            if (!forwardMatrix512.invert(inverseMatrix)) {
                return fullTarget.copy(Bitmap.Config.ARGB_8888, true)
            }

            val finalComposite = fullTarget.copy(Bitmap.Config.ARGB_8888, true)
            val finalCanvas = Canvas(finalComposite)
            val blendPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
                alpha = (swapOpacity.coerceIn(0.1f, 1.0f) * 255f).roundToInt()
            }
            finalCanvas.drawBitmap(masked512, inverseMatrix, blendPaint)
            return finalComposite
        } finally {
            if (!masked512.isRecycled) masked512.recycle()
        }
    }
}
