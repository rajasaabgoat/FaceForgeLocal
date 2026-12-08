package com.faceforge.nord4

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.net.UnknownHostException
import kotlin.coroutines.coroutineContext

data class ModelSpec(
    val id: String,
    val title: String,
    val subtitle: String,
    val fileName: String,
    val minBytes: Long,
    val approxMb: Int,
    val isOptional: Boolean = false,
    val mirrorUrls: List<String>
)

object ModelDownloadManager {

    val ALL_MODELS = listOf(
        ModelSpec(
            id = "arcface",
            title = "ArcFace w600k_r50.onnx",
            subtitle = "512-D facial identity encoder (RGB NCHW)",
            fileName = "w600k_r50.onnx",
            minBytes = 160_000_000L,
            approxMb = 166,
            isOptional = false,
            mirrorUrls = listOf(
                "https://huggingface.co/maze/faceX/resolve/main/w600k_r50.onnx",
                "https://huggingface.co/yolkailtd/face-swap-models/resolve/main/insightface/models/buffalo_l/w600k_r50.onnx",
                "https://huggingface.co/immich-app/buffalo_l/resolve/main/recognition/model.onnx",
                "https://hf-mirror.com/maze/faceX/resolve/main/w600k_r50.onnx"
            )
        ),
        ModelSpec(
            id = "inswapper",
            title = "InSwapper inswapper_128.onnx",
            subtitle = "Neural face swap generator paired with bundled emap.bin",
            fileName = "inswapper_128.onnx",
            minBytes = 500_000_000L,
            approxMb = 528,
            isOptional = false,
            mirrorUrls = listOf(
                "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
                "https://huggingface.co/ModelsLab/inswapper/resolve/main/inswapper_128.onnx",
                "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
                "https://hf-mirror.com/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
            )
        ),
        ModelSpec(
            id = "gfpgan",
            title = "GFPGANv1.4.onnx",
            subtitle = "512x512 HD skin, eye & texture restoration",
            fileName = "GFPGANv1.4.onnx",
            minBytes = 300_000_000L,
            approxMb = 332,
            isOptional = false,
            mirrorUrls = listOf(
                "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
                "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/facerestore_models/GFPGANv1.4.onnx",
                "https://hf-mirror.com/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx"
            )
        ),
        ModelSpec(
            id = "scrfd",
            title = "SCRFD det_10g.onnx (Anime / 3D / Multi-Face)",
            subtitle = "InsightFace neural detector for CGI, stylized & angled faces",
            fileName = "det_10g.onnx",
            minBytes = 15_000_000L,
            approxMb = 17,
            isOptional = true,
            mirrorUrls = listOf(
                "https://huggingface.co/maze/faceX/resolve/main/det_10g.onnx",
                "https://huggingface.co/Nomnommish/FaceDetection/resolve/main/det_10g.onnx",
                "https://huggingface.co/immich-app/buffalo_l/resolve/main/detection/model.onnx",
                "https://hf-mirror.com/maze/faceX/resolve/main/det_10g.onnx"
            )
        )
    )

    fun modelsDir(context: Context): File {
        val dir = File(context.filesDir, "onnx_models")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun getModelFile(context: Context, fileName: String): File = File(modelsDir(context), fileName)

    fun isModelReady(context: Context, spec: ModelSpec): Boolean {
        val f = getModelFile(context, spec.fileName)
        return f.exists() && f.length() >= spec.minBytes
    }

    fun areCoreModelsReady(context: Context, requireGfpgan: Boolean = true): Boolean {
        return ALL_MODELS.all { spec ->
            when {
                spec.isOptional -> true
                !requireGfpgan && spec.id == "gfpgan" -> true
                else -> isModelReady(context, spec)
            }
        }
    }

    fun getTotalStorageMb(context: Context): Float {
        val bytes = ALL_MODELS.sumOf { spec ->
            val f = getModelFile(context, spec.fileName)
            if (f.exists()) f.length() else 0L
        }
        return bytes / (1024f * 1024f)
    }

    fun deleteModel(context: Context, spec: ModelSpec) {
        val f = getModelFile(context, spec.fileName)
        if (f.exists()) f.delete()
        val part = File(modelsDir(context), "${spec.fileName}.part")
        if (part.exists()) part.delete()
    }

    suspend fun downloadModels(
        context: Context,
        specs: List<ModelSpec>,
        onProgress: (modelTitle: String, downloadedMb: Float, totalMb: Float, fraction: Float) -> Unit
    ): Result<Unit> = withContext(Dispatchers.IO) {
        try {
            val isSingleRequest = specs.size == 1
            for (spec in specs) {
                coroutineContext.ensureActive()
                val destFile = getModelFile(context, spec.fileName)
                if (destFile.exists() && destFile.length() >= spec.minBytes) {
                    val mb = destFile.length() / (1024f * 1024f)
                    withContext(Dispatchers.Main.immediate) {
                        onProgress(spec.title, mb, mb, 1f)
                    }
                    continue
                }

                val tempFile = File(modelsDir(context), "${spec.fileName}.part")
                var success = false
                var lastError: Throwable? = null

                for (mirrorUrl in spec.mirrorUrls) {
                    coroutineContext.ensureActive()
                    try {
                        if (tempFile.exists()) tempFile.delete()
                        downloadFromUrl(mirrorUrl, tempFile) { dlBytes, totalBytes ->
                            val dlMb = dlBytes / (1024f * 1024f)
                            val totMb = if (totalBytes > 0) totalBytes / (1024f * 1024f) else spec.approxMb.toFloat()
                            val frac = if (totalBytes > 0) (dlBytes.toFloat() / totalBytes).coerceIn(0f, 1f) else 0f
                            withContext(Dispatchers.Main.immediate) {
                                onProgress(spec.title, dlMb, totMb, frac)
                            }
                        }

                        if (tempFile.exists() && tempFile.length() >= spec.minBytes) {
                            if (destFile.exists()) destFile.delete()
                            if (!tempFile.renameTo(destFile)) {
                                tempFile.copyTo(destFile, overwrite = true)
                                tempFile.delete()
                            }
                            success = true
                            break
                        }
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (e: Throwable) {
                        lastError = e
                    }
                }

                if (!success) {
                    if (spec.isOptional && !isSingleRequest) {
                        continue
                    }
                    val reason = when (lastError) {
                        is UnknownHostException ->
                            "Cannot reach server (DNS failed). Check internet or set Private DNS to dns.google in phone Settings."
                        else -> lastError?.message ?: "All mirrors failed"
                    }
                    return@withContext Result.failure(
                        IllegalStateException("Failed to download ${spec.fileName}: $reason")
                    )
                }
            }
            Result.success(Unit)
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            Result.failure(Exception(t.message ?: "Model download failed", t))
        }
    }

    private suspend fun downloadFromUrl(
        urlString: String,
        dest: File,
        onBytes: suspend (Long, Long) -> Unit
    ) {
        var currentUrl = urlString
        var redirects = 0
        while (redirects < 10) {
            coroutineContext.ensureActive()
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 25_000
                readTimeout = 45_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "Mozilla/5.0 (Linux; Android 14) FaceForgeStudio/3.2")
                setRequestProperty("Accept", "*/*")
            }
            try {
                conn.connect()
                val code = conn.responseCode
                if (code in 301..308) {
                    val location = conn.getHeaderField("Location") ?: break
                    currentUrl = URL(URL(currentUrl), location).toString()
                    redirects++
                    continue
                }
                if (code != HttpURLConnection.HTTP_OK) {
                    throw IllegalStateException("HTTP $code from $currentUrl")
                }

                val totalBytes = conn.contentLengthLong
                conn.inputStream.use { input ->
                    FileOutputStream(dest).use { output ->
                        val buffer = ByteArray(128 * 1024)
                        var downloaded = 0L
                        var lastReport = 0L
                        while (true) {
                            coroutineContext.ensureActive()
                            val read = input.read(buffer)
                            if (read == -1) break
                            output.write(buffer, 0, read)
                            downloaded += read
                            if (downloaded - lastReport >= 262_144L || (totalBytes > 0 && downloaded == totalBytes)) {
                                onBytes(downloaded, totalBytes)
                                lastReport = downloaded
                            }
                        }
                        output.flush()
                    }
                }
                return
            } finally {
                conn.disconnect()
            }
        }
        throw IllegalStateException("Too many redirects for $urlString")
    }
}
