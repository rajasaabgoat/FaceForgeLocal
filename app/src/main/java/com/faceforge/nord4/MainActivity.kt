package com.faceforge.nord4

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddAPhoto
import androidx.compose.material.icons.filled.AutoFixHigh
import androidx.compose.material.icons.filled.BookmarkAdd
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.CloudDownload
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.TouchApp
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Undo
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import kotlin.math.roundToInt

private val ObsidianBg = Color(0xFF09090B)
private val CardBg = Color(0xFF141418)
private val ElevatedBg = Color(0xFF1C1C22)
private val BorderHairline = Color(0xFF27272A)
private val VioletAccent = Color(0xFF8B5CF6)
private val VioletTint = Color(0xFF2E1065)
private val EmeraldOk = Color(0xFF10B981)
private val AmberWarn = Color(0xFFF59E0B)
private val ErrorRed = Color(0xFFF87171)
private val TextMain = Color(0xFFFAFAFA)
private val TextMuted = Color(0xFFA1A1AA)

private val PIN_STEPS = listOf(
    "1/5: Tap Left Eye (viewer's left)",
    "2/5: Tap Right Eye (viewer's right)",
    "3/5: Tap Nose Tip",
    "4/5: Tap Left Mouth Corner",
    "5/5: Tap Right Mouth Corner"
)

private val StudioColorScheme = darkColorScheme(
    primary = VioletAccent,
    secondary = Color(0xFFA78BFA),
    background = ObsidianBg,
    surface = CardBg,
    onPrimary = Color.White,
    onBackground = TextMain,
    onSurface = TextMain
)

class MainActivity : ComponentActivity() {
    private lateinit var pipeline: FaceSwapPipeline

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        pipeline = FaceSwapPipeline(applicationContext)

        setContent {
            MaterialTheme(colorScheme = StudioColorScheme) {
                FaceForgeStudioRoot(pipeline = pipeline)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        pipeline.close()
    }
}

@Composable
fun FaceForgeStudioRoot(pipeline: FaceSwapPipeline) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val mainScrollState = rememberScrollState()

    var activeTab by remember { mutableIntStateOf(0) } // 0 = Forge, 1 = Identities, 2 = Models
    var isPinDragging by remember { mutableStateOf(false) }

    // Studio Config (activePreset becomes null whenever user customizes any slider)
    var activePreset by remember { mutableStateOf<SwapPreset?>(SwapPreset.NATURAL) }
    var config by remember { mutableStateOf(SwapPreset.NATURAL.config) }
    var showStudioSliders by remember { mutableStateOf(false) }

    // Model state
    var modelsRefreshTick by remember { mutableIntStateOf(0) }
    var isDownloading by remember { mutableStateOf(false) }
    var dlTitle by remember { mutableStateOf("") }
    var dlProgress by remember { mutableFloatStateOf(0f) }
    var dlStats by remember { mutableStateOf("") }

    val coreModelsReady = remember(modelsRefreshTick, config.useGfpganHd) {
        ModelDownloadManager.areCoreModelsReady(context, requireGfpgan = config.useGfpganHd)
    }

    // Active Source Identity State (sourceBitmaps capped at 720px to keep RAM lean)
    val sourceBitmaps = remember { mutableStateListOf<Bitmap>() }
    var currentEmbedding by remember { mutableStateOf<FloatArray?>(null) }
    var currentAvatarBase64 by remember { mutableStateOf<String?>(null) }
    var activeIdentityName by remember { mutableStateOf("No source identity selected") }

    // Saved Identities Vault
    var savedProfiles by remember { mutableStateOf(IdentityProfileStore.loadProfiles(context)) }
    var selectedProfileId by remember { mutableStateOf<String?>(null) }
    var showSaveProfileDialog by remember { mutableStateOf(false) }
    var newProfileName by remember { mutableStateOf("") }
    var showManualSourcePinDialog by remember { mutableStateOf(false) }

    // Target Image, Multi-Pass Group History, Multi-Face & Manual Pinning State
    var originalTargetBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var targetBitmap by remember { mutableStateOf<Bitmap?>(null) }
    val groupSwapHistory = remember { mutableStateListOf<Bitmap>() }
    var detectedFaces by remember { mutableStateOf<List<DetectedFaceLandmarks>>(emptyList()) }
    var selectedFaceIndex by remember { mutableIntStateOf(0) }
    var manualTargetMode by remember { mutableStateOf(false) }
    val manualTargetPins = remember { mutableStateListOf<Pair<Float, Float>>() }
    var manualTargetFace by remember { mutableStateOf<DetectedFaceLandmarks?>(null) }

    var resultBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var isProcessing by remember { mutableStateOf(false) }
    var errorMessage by remember { mutableStateOf<String?>(null) }
    var statusText by remember { mutableStateOf("Ready • 4-Thread ARM64 ONNX + SCRFD + YCbCr Lighting") }

    fun updateCustomConfig(transform: (SwapConfig) -> SwapConfig) {
        activePreset = null
        config = transform(config)
    }

    suspend fun runTargetScan(bmp: Bitmap) {
        try {
            val faces = withContext(Dispatchers.Default) {
                FaceAligner.detectAllFaces(bmp, pipeline.scrfdDetector)
            }
            detectedFaces = faces
            selectedFaceIndex = 0
            if (faces.isEmpty()) {
                manualTargetMode = true
                statusText = "No auto-face found — tap 5 pins on the character (drag any pin to fine-tune)."
            } else {
                manualTargetMode = false
                val tag = faces[0].sourceTag
                statusText = if (faces.size > 1) {
                    "Found ${faces.size} faces ($tag) — tap any box to choose who to swap."
                } else {
                    "Face locked ($tag • ${bmp.width}x${bmp.height})."
                }
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            detectedFaces = emptyList()
            selectedFaceIndex = 0
            manualTargetMode = true
            errorMessage = t.message ?: "Face scan failed — you can still place 5 manual pins."
            statusText = "Auto-scan unavailable — tap 5 pins on the face."
        }
    }

    suspend fun extractSourceNow() {
        if (sourceBitmaps.isEmpty()) return
        if (!ModelDownloadManager.areCoreModelsReady(context, requireGfpgan = false)) {
            statusText = "Source photos loaded. Download models in Models tab first."
            return
        }
        isProcessing = true
        errorMessage = null
        try {
            val res = pipeline.buildMultiPhotoIdentityEmbedding(sourceBitmaps.toList()) { step ->
                statusText = step
            }
            res.onSuccess { extracted ->
                currentEmbedding = extracted.meanEmbedding
                currentAvatarBase64 = extracted.avatarBase64
                activeIdentityName = "Extracted (${extracted.validFaceCount}/${sourceBitmaps.size} photos)"
                statusText = "512-D ArcFace identity ready (${extracted.validFaceCount} face(s) fused)."
            }.onFailure { err ->
                currentEmbedding = null
                errorMessage = err.message ?: "Failed to extract source face."
                statusText = "Auto-detect missed source face. Tap 'Manual 5-Pin Stylized Source' to mark 5 points."
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            currentEmbedding = null
            errorMessage = t.message ?: "Unexpected error extracting source identity."
            statusText = "Source extraction failed."
        } finally {
            isProcessing = false
        }
    }

    val sourcePicker = rememberLauncherForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris.isNotEmpty() && !isProcessing && !isDownloading) {
            scope.launch {
                isProcessing = true
                errorMessage = null
                statusText = "Decoding source photos..."
                try {
                    val loaded = withContext(Dispatchers.IO) {
                        uris.take(8).mapNotNull { uri ->
                            FaceAligner.loadExifCorrectedBitmap(context, uri, maxDimension = 720)
                        }
                    }
                    if (loaded.isEmpty()) {
                        errorMessage = "Could not decode the selected reference photo(s)."
                        statusText = "Please try another image."
                    } else {
                        sourceBitmaps.clear()
                        sourceBitmaps.addAll(loaded)
                        selectedProfileId = null
                        currentEmbedding = null
                        extractSourceNow()
                    }
                } catch (ce: CancellationException) {
                    throw ce
                } catch (t: Throwable) {
                    errorMessage = t.message ?: "Could not load source photo(s)."
                    statusText = "Source photo load failed."
                } finally {
                    isProcessing = false
                }
            }
        }
    }

    val targetPicker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null && !isProcessing && !isDownloading) {
            scope.launch {
                isProcessing = true
                errorMessage = null
                resultBitmap = null
                groupSwapHistory.clear()
                manualTargetPins.clear()
                manualTargetFace = null
                statusText = "Loading & scanning target image..."
                try {
                    val bmp = withContext(Dispatchers.IO) {
                        FaceAligner.loadExifCorrectedBitmap(context, uri, maxDimension = 1600)
                    }
                    if (bmp != null) {
                        originalTargetBitmap = bmp
                        targetBitmap = bmp
                        runTargetScan(bmp)
                    } else {
                        errorMessage = "Could not decode target image."
                        statusText = "Target load failed."
                    }
                } catch (ce: CancellationException) {
                    throw ce
                } catch (t: Throwable) {
                    errorMessage = t.message ?: "Could not load target image."
                    statusText = "Target load failed."
                } finally {
                    isProcessing = false
                }
            }
        }
    }

    val activeTargetFace: DetectedFaceLandmarks? = when {
        manualTargetMode -> manualTargetFace
        detectedFaces.isNotEmpty() -> detectedFaces.getOrNull(selectedFaceIndex)
        else -> null
    }

    Scaffold(
        containerColor = ObsidianBg,
        bottomBar = {
            NavigationBar(
                containerColor = CardBg,
                tonalElevation = 0.dp
            ) {
                NavigationBarItem(
                    selected = activeTab == 0,
                    onClick = { activeTab = 0 },
                    icon = { Icon(Icons.Default.AutoFixHigh, contentDescription = "Forge") },
                    label = { Text("Forge", fontSize = 11.sp) },
                    colors = NavigationBarItemDefaults.colors(
                        selectedIconColor = VioletAccent,
                        selectedTextColor = TextMain,
                        indicatorColor = VioletTint,
                        unselectedIconColor = TextMuted,
                        unselectedTextColor = TextMuted
                    )
                )
                NavigationBarItem(
                    selected = activeTab == 1,
                    onClick = { activeTab = 1 },
                    icon = { Icon(Icons.Default.Face, contentDescription = "Identities") },
                    label = { Text("Identities (${savedProfiles.size})", fontSize = 11.sp) },
                    colors = NavigationBarItemDefaults.colors(
                        selectedIconColor = VioletAccent,
                        selectedTextColor = TextMain,
                        indicatorColor = VioletTint,
                        unselectedIconColor = TextMuted,
                        unselectedTextColor = TextMuted
                    )
                )
                NavigationBarItem(
                    selected = activeTab == 2,
                    onClick = { activeTab = 2 },
                    icon = { Icon(Icons.Default.Memory, contentDescription = "Models") },
                    label = { Text(if (coreModelsReady) "Models" else "Setup!", fontSize = 11.sp) },
                    colors = NavigationBarItemDefaults.colors(
                        selectedIconColor = VioletAccent,
                        selectedTextColor = TextMain,
                        indicatorColor = VioletTint,
                        unselectedIconColor = if (coreModelsReady) TextMuted else AmberWarn,
                        unselectedTextColor = if (coreModelsReady) TextMuted else AmberWarn
                    )
                )
            }
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(mainScrollState, enabled = !isPinDragging)
                .padding(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            // Top Studio Header
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column {
                    Text("FaceForge Studio", fontSize = 21.sp, fontWeight = FontWeight.Bold, color = TextMain)
                    Text("v3.2 • Offline ONNX • Snapdragon 7+ Gen 3", fontSize = 11.sp, color = TextMuted)
                }
                Box(
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(if (coreModelsReady) Color(0xFF064E3B) else VioletTint)
                        .border(1.dp, if (coreModelsReady) EmeraldOk else VioletAccent, CircleShape)
                        .clickable { activeTab = 2 }
                        .padding(horizontal = 10.dp, vertical = 5.dp)
                ) {
                    Text(
                        text = if (coreModelsReady) "ENGINE READY" else "DOWNLOAD MODELS",
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = TextMain
                    )
                }
            }

            // Global Error Banner (visible across Forge, Identities & Models tabs)
            if (errorMessage != null) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color(0xFF2B1216))
                        .border(1.dp, ErrorRed.copy(alpha = 0.6f), RoundedCornerShape(12.dp))
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Icon(Icons.Default.Warning, contentDescription = null, tint = ErrorRed, modifier = Modifier.size(18.dp))
                    Text(
                        text = errorMessage ?: "",
                        color = ErrorRed,
                        fontSize = 12.sp,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(
                        onClick = { errorMessage = null },
                        modifier = Modifier.size(24.dp)
                    ) {
                        Icon(Icons.Default.Close, contentDescription = "Dismiss", tint = ErrorRed, modifier = Modifier.size(16.dp))
                    }
                }
            }

            // Global Status & Spinner Bar (visible across all tabs)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(CardBg)
                    .border(1.dp, BorderHairline, RoundedCornerShape(10.dp))
                    .padding(horizontal = 10.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (isProcessing || isDownloading) {
                    CircularProgressIndicator(modifier = Modifier.size(14.dp), strokeWidth = 2.dp, color = VioletAccent)
                } else {
                    Box(modifier = Modifier.size(7.dp).clip(CircleShape).background(if (coreModelsReady) EmeraldOk else AmberWarn))
                }
                Text(
                    text = if (isDownloading && dlTitle.isNotEmpty()) "Downloading: $dlTitle" else statusText,
                    fontSize = 11.sp,
                    color = TextMuted,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }

            // ==================================================================
            // TAB 0: FORGE STUDIO WORKSPACE
            // ==================================================================
            if (activeTab == 0) {
                if (!coreModelsReady) {
                    Card(
                        modifier = Modifier.fillMaxWidth().clickable { activeTab = 2 },
                        colors = CardDefaults.cardColors(containerColor = VioletTint.copy(alpha = 0.45f)),
                        border = BorderStroke(1.dp, VioletAccent),
                        shape = RoundedCornerShape(14.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(14.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Icon(Icons.Default.CloudDownload, contentDescription = null, tint = VioletAccent)
                            Column(modifier = Modifier.weight(1f)) {
                                Text("Neural Weights Required", fontWeight = FontWeight.SemiBold, fontSize = 14.sp, color = TextMain)
                                Text("Tap here to download ArcFace, InSwapper, GFPGAN & SCRFD (~1.05 GB).", fontSize = 11.sp, color = TextMuted)
                            }
                        }
                    }
                }

                // Active Source Identity Strip
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(containerColor = CardBg),
                    border = BorderStroke(1.dp, BorderHairline),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text("Source Identity", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = TextMain)
                                Text(activeIdentityName, fontSize = 12.sp, color = VioletAccent, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            }
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                OutlinedButton(
                                    enabled = !isProcessing && !isDownloading,
                                    onClick = { sourcePicker.launch("image/*") },
                                    border = BorderStroke(1.dp, VioletAccent)
                                ) {
                                    Icon(Icons.Default.AddAPhoto, contentDescription = null, tint = VioletAccent, modifier = Modifier.size(16.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Pick", fontSize = 12.sp, color = TextMain)
                                }
                                if (currentEmbedding != null && selectedProfileId == null) {
                                    IconButton(
                                        enabled = !isProcessing,
                                        onClick = { showSaveProfileDialog = true }
                                    ) {
                                        Icon(Icons.Default.BookmarkAdd, contentDescription = "Save Profile", tint = VioletAccent)
                                    }
                                }
                            }
                        }

                        if (savedProfiles.isNotEmpty()) {
                            Row(
                                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                savedProfiles.forEach { profile ->
                                    val sel = profile.id == selectedProfileId
                                    val thumb = remember(profile.id, profile.avatarBase64) { profile.decodeAvatarBitmap() }
                                    val thumbImg = remember(thumb) {
                                        if (thumb != null && !thumb.isRecycled) thumb.asImageBitmap() else null
                                    }
                                    Row(
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(12.dp))
                                            .background(if (sel) VioletTint else ElevatedBg)
                                            .border(1.dp, if (sel) VioletAccent else BorderHairline, RoundedCornerShape(12.dp))
                                            .clickable(enabled = !isProcessing) {
                                                selectedProfileId = profile.id
                                                currentEmbedding = profile.meanArcFaceEmbedding
                                                currentAvatarBase64 = profile.avatarBase64
                                                activeIdentityName = "${profile.name} (${profile.photoCount}p)"
                                                sourceBitmaps.clear()
                                                statusText = "Switched active identity to '${profile.name}'."
                                            }
                                            .padding(horizontal = 8.dp, vertical = 6.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                                    ) {
                                        if (thumbImg != null) {
                                            Image(
                                                bitmap = thumbImg,
                                                contentDescription = null,
                                                contentScale = ContentScale.Crop,
                                                modifier = Modifier.size(26.dp).clip(CircleShape)
                                            )
                                        } else {
                                            Icon(Icons.Default.Face, contentDescription = null, tint = VioletAccent, modifier = Modifier.size(20.dp))
                                        }
                                        Text(profile.name, fontSize = 12.sp, color = TextMain, fontWeight = if (sel) FontWeight.SemiBold else FontWeight.Normal)
                                    }
                                }
                            }
                        }

                        if (sourceBitmaps.isNotEmpty() && coreModelsReady) {
                            OutlinedButton(
                                enabled = !isProcessing && !isDownloading,
                                onClick = { showManualSourcePinDialog = true },
                                modifier = Modifier.fillMaxWidth(),
                                border = BorderStroke(1.dp, if (currentEmbedding == null) AmberWarn else BorderHairline)
                            ) {
                                Icon(Icons.Default.TouchApp, contentDescription = null, tint = if (currentEmbedding == null) AmberWarn else TextMuted, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    text = if (currentEmbedding == null) "Manual 5-Pin Stylized Source (${sourceBitmaps.size} photo(s))" else "Override Source With Manual 5-Pin",
                                    color = if (currentEmbedding == null) AmberWarn else TextMuted,
                                    fontSize = 12.sp
                                )
                            }
                        }
                    }
                }

                // Target Studio Card
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(containerColor = CardBg),
                    border = BorderStroke(1.dp, BorderHairline),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Target Canvas", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = TextMain)
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                                IconButton(onClick = { showStudioSliders = !showStudioSliders }) {
                                    Icon(Icons.Default.Tune, contentDescription = "Tuning", tint = if (showStudioSliders) VioletAccent else TextMuted)
                                }
                                OutlinedButton(
                                    enabled = !isProcessing && !isDownloading,
                                    onClick = { targetPicker.launch("image/*") },
                                    border = BorderStroke(1.dp, VioletAccent)
                                ) {
                                    Icon(Icons.Default.Image, contentDescription = null, tint = VioletAccent, modifier = Modifier.size(16.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Select Target", fontSize = 12.sp, color = TextMain)
                                }
                            }
                        }

                        // Quality Preset Strip (+ Custom indicator when sliders modified)
                        Row(
                            modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            SwapPreset.entries.forEach { preset ->
                                val isSel = activePreset == preset
                                FilterChip(
                                    selected = isSel,
                                    onClick = {
                                        activePreset = preset
                                        config = preset.config
                                    },
                                    label = { Text(preset.label, fontSize = 11.sp) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = VioletTint,
                                        selectedLabelColor = TextMain
                                    )
                                )
                            }
                            if (activePreset == null) {
                                FilterChip(
                                    selected = true,
                                    onClick = { showStudioSliders = !showStudioSliders },
                                    label = { Text("Custom", fontSize = 11.sp) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = ElevatedBg,
                                        selectedLabelColor = VioletAccent
                                    )
                                )
                            }
                        }

                        // Expandable Studio Tuning Panel
                        if (showStudioSliders) {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(ObsidianBg)
                                    .border(1.dp, BorderHairline, RoundedCornerShape(12.dp))
                                    .padding(12.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                                    Text("GFPGANv1.4 HD Restoration", fontSize = 12.sp, color = TextMain)
                                    Switch(
                                        checked = config.useGfpganHd,
                                        onCheckedChange = { v -> updateCustomConfig { it.copy(useGfpganHd = v) } },
                                        colors = SwitchDefaults.colors(checkedThumbColor = Color.White, checkedTrackColor = VioletAccent)
                                    )
                                }
                                if (config.useGfpganHd) {
                                    SliderRow("HD Texture Strength", config.gfpganStrength, 0.2f..1.0f) { v -> updateCustomConfig { it.copy(gfpganStrength = v) } }
                                }
                                SliderRow("YCbCr Skin Tone Match", config.skinToneStrength, 0f..1.0f) { v -> updateCustomConfig { it.copy(skinToneStrength = v) } }
                                SliderRow("Directional Lighting Wrap", config.lightingStrength, 0f..1.0f) { v -> updateCustomConfig { it.copy(lightingStrength = v) } }
                                SliderRow("Mask Tightness (Hair/Glasses)", config.maskInset, 0.78f..1.04f) { v -> updateCustomConfig { it.copy(maskInset = v) } }
                                SliderRow("Edge Feather Softness", config.edgeFeatherPx, 8f..36f, suffix = "px", asPercent = false) { v -> updateCustomConfig { it.copy(edgeFeatherPx = v) } }
                                SliderRow("Micro-Sharpen", config.sharpenStrength, 0f..0.6f) { v -> updateCustomConfig { it.copy(sharpenStrength = v) } }
                                SliderRow("Swap Blend Opacity", config.swapOpacity, 0.5f..1.0f) { v -> updateCustomConfig { it.copy(swapOpacity = v) } }

                                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                                    Text("Preserve Target Teeth & Tongue", fontSize = 12.sp, color = TextMain)
                                    Switch(
                                        checked = config.preserveInnerMouth,
                                        onCheckedChange = { v -> updateCustomConfig { it.copy(preserveInnerMouth = v) } },
                                        colors = SwitchDefaults.colors(checkedThumbColor = Color.White, checkedTrackColor = VioletAccent)
                                    )
                                }
                            }
                        }

                        // Target Pinning Controls & Multi-Pass Undo Bar
                        if (targetBitmap != null && resultBitmap == null) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                FilterChip(
                                    selected = manualTargetMode,
                                    onClick = {
                                        manualTargetMode = !manualTargetMode
                                        manualTargetPins.clear()
                                        manualTargetFace = null
                                        if (manualTargetMode) statusText = PIN_STEPS[0]
                                    },
                                    label = { Text(if (manualTargetMode) "5-Pin Active (Tap & Drag)" else "Manual 5-Pin (Anime/3D)", fontSize = 11.sp) },
                                    leadingIcon = { Icon(Icons.Default.TouchApp, contentDescription = null, modifier = Modifier.size(14.dp)) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = AmberWarn.copy(alpha = 0.22f),
                                        selectedLabelColor = AmberWarn
                                    )
                                )
                                Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                                    if (groupSwapHistory.isNotEmpty() && !manualTargetMode) {
                                        TextButton(
                                            enabled = !isProcessing,
                                            onClick = {
                                                scope.launch {
                                                    isProcessing = true
                                                    try {
                                                        val prev = groupSwapHistory.removeAt(groupSwapHistory.lastIndex)
                                                        targetBitmap = prev
                                                        resultBitmap = null
                                                        runTargetScan(prev)
                                                        statusText = "Reverted last group swap pass."
                                                    } catch (ce: CancellationException) {
                                                        throw ce
                                                    } catch (t: Throwable) {
                                                        errorMessage = t.message ?: "Failed to revert pass."
                                                    } finally {
                                                        isProcessing = false
                                                    }
                                                }
                                            }
                                        ) {
                                            Icon(Icons.Default.Undo, contentDescription = "Undo group swap", tint = AmberWarn, modifier = Modifier.size(16.dp))
                                            Spacer(modifier = Modifier.width(3.dp))
                                            Text("Undo Pass", fontSize = 11.sp, color = AmberWarn)
                                        }
                                    }
                                    if (manualTargetMode && manualTargetPins.isNotEmpty()) {
                                        IconButton(
                                            onClick = {
                                                manualTargetPins.removeAt(manualTargetPins.lastIndex)
                                                manualTargetFace = null
                                                statusText = PIN_STEPS[manualTargetPins.size.coerceAtMost(4)]
                                            },
                                            modifier = Modifier.size(32.dp)
                                        ) { Icon(Icons.Default.Undo, contentDescription = "Undo pin", tint = TextMain, modifier = Modifier.size(18.dp)) }
                                        IconButton(
                                            onClick = {
                                                manualTargetPins.clear()
                                                manualTargetFace = null
                                                statusText = PIN_STEPS[0]
                                            },
                                            modifier = Modifier.size(32.dp)
                                        ) { Icon(Icons.Default.Refresh, contentDescription = "Reset pins", tint = TextMain, modifier = Modifier.size(18.dp)) }
                                    }
                                }
                            }

                            if (manualTargetMode) {
                                val bannerText = if (manualTargetPins.size < 5) PIN_STEPS[manualTargetPins.size] else "All 5 pins placed! Drag any pin to fine-tune, then tap Forge."
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(if (manualTargetPins.size == 5) EmeraldOk.copy(alpha = 0.18f) else AmberWarn.copy(alpha = 0.18f))
                                        .padding(horizontal = 10.dp, vertical = 6.dp)
                                ) {
                                    Text(bannerText, fontSize = 11.sp, fontWeight = FontWeight.Medium, color = if (manualTargetPins.size == 5) EmeraldOk else AmberWarn)
                                }
                            }
                        }

                        // Preview Area: Split-Screen Curtain OR Interactive Target Canvas
                        val origBmp = originalTargetBitmap ?: targetBitmap
                        val tgtBmp = targetBitmap
                        val resBmp = resultBitmap
                        if (origBmp != null && resBmp != null && !origBmp.isRecycled && !resBmp.isRecycled) {
                            BeforeAfterSplitPreview(originalBitmap = origBmp, swappedBitmap = resBmp)
                        } else if (tgtBmp != null && !tgtBmp.isRecycled) {
                            InteractiveTargetCanvas(
                                bitmap = tgtBmp,
                                detectedFaces = detectedFaces,
                                selectedFaceIndex = selectedFaceIndex,
                                onSelectFace = { idx ->
                                    selectedFaceIndex = idx
                                    statusText = "Selected Face #${idx + 1} of ${detectedFaces.size}."
                                },
                                manualMode = manualTargetMode,
                                manualPins = manualTargetPins,
                                onAddPin = { x, y ->
                                    if (manualTargetPins.size < 5) {
                                        manualTargetPins.add(Pair(x, y))
                                        if (manualTargetPins.size == 5) {
                                            manualTargetFace = FaceAligner.createFromManualPoints(manualTargetPins.toList())
                                            statusText = "5 manual landmarks locked! Drag any pin to adjust."
                                        } else {
                                            statusText = PIN_STEPS[manualTargetPins.size]
                                        }
                                    }
                                },
                                onMovePin = { idx, nx, ny ->
                                    if (idx in manualTargetPins.indices) {
                                        manualTargetPins[idx] = Pair(nx, ny)
                                        if (manualTargetPins.size == 5) {
                                            manualTargetFace = FaceAligner.createFromManualPoints(manualTargetPins.toList())
                                        }
                                    }
                                },
                                onPinDragActive = { active -> isPinDragging = active }
                            )
                        }

                        // Main Action Button (Strictly requires activeTargetFace != null)
                        val canForge = !isProcessing &&
                            !isDownloading &&
                            coreModelsReady &&
                            currentEmbedding != null &&
                            targetBitmap != null &&
                            activeTargetFace != null

                        val forgeLabel = when {
                            resultBitmap != null -> "Re-Forge With Current Tuning"
                            targetBitmap != null && activeTargetFace == null -> "Place 5 Pins or Select a Face First"
                            else -> "Forge Face Swap"
                        }

                        Button(
                            onClick = {
                                val emb = currentEmbedding ?: return@Button
                                val tgt = targetBitmap ?: return@Button
                                val face = activeTargetFace ?: return@Button
                                scope.launch {
                                    isProcessing = true
                                    errorMessage = null
                                    try {
                                        val swapRes = pipeline.executeSwap(
                                            meanSourceEmbedding = emb,
                                            targetBitmap = tgt,
                                            selectedTargetFace = face,
                                            config = config
                                        ) { step -> statusText = step }

                                        swapRes.onSuccess { outBmp -> resultBitmap = outBmp }
                                            .onFailure { err ->
                                                errorMessage = err.message ?: "Swap failed."
                                                statusText = "Swap failed."
                                            }
                                    } catch (ce: CancellationException) {
                                        throw ce
                                    } catch (t: Throwable) {
                                        errorMessage = t.message ?: "Swap failed unexpectedly."
                                        statusText = "Swap failed."
                                    } finally {
                                        isProcessing = false
                                    }
                                }
                            },
                            enabled = canForge,
                            modifier = Modifier.fillMaxWidth().height(48.dp),
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(containerColor = VioletAccent)
                        ) {
                            Icon(Icons.Default.AutoFixHigh, contentDescription = null)
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(forgeLabel, fontWeight = FontWeight.SemiBold)
                        }

                        // Export, Share, Edit Pins & Multi-Pass Group Swap Actions
                        if (resultBitmap != null) {
                            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                OutlinedButton(
                                    onClick = {
                                        val bmp = resultBitmap ?: return@OutlinedButton
                                        scope.launch {
                                            val uri = saveBitmapToGallery(context, bmp)
                                            if (uri != null) {
                                                Toast.makeText(context, "Saved PNG to Pictures/FaceForgeNord4", Toast.LENGTH_SHORT).show()
                                                statusText = "Saved lossless PNG to Gallery."
                                            } else {
                                                Toast.makeText(context, "Gallery export failed", Toast.LENGTH_SHORT).show()
                                            }
                                        }
                                    },
                                    modifier = Modifier.weight(1f),
                                    border = BorderStroke(1.dp, VioletAccent)
                                ) {
                                    Icon(Icons.Default.SaveAlt, contentDescription = null, tint = VioletAccent, modifier = Modifier.size(16.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Save PNG", fontSize = 12.sp, color = TextMain)
                                }

                                OutlinedButton(
                                    onClick = {
                                        val bmp = resultBitmap ?: return@OutlinedButton
                                        scope.launch { shareBitmap(context, bmp) }
                                    },
                                    modifier = Modifier.weight(1f),
                                    border = BorderStroke(1.dp, BorderHairline)
                                ) {
                                    Icon(Icons.Default.Share, contentDescription = null, tint = TextMain, modifier = Modifier.size(16.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Share", fontSize = 12.sp, color = TextMain)
                                }
                            }

                            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                OutlinedButton(
                                    onClick = {
                                        resultBitmap = null
                                        statusText = "Back to target canvas — adjust face box or pins."
                                    },
                                    modifier = Modifier.weight(1f),
                                    border = BorderStroke(1.dp, BorderHairline)
                                ) {
                                    Icon(Icons.Default.Undo, contentDescription = null, tint = TextMuted, modifier = Modifier.size(15.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Adjust Target", fontSize = 11.sp, color = TextMuted)
                                }

                                OutlinedButton(
                                    enabled = !isProcessing,
                                    onClick = {
                                        val committed = resultBitmap ?: return@OutlinedButton
                                        val previousTarget = targetBitmap
                                        scope.launch {
                                            isProcessing = true
                                            try {
                                                if (previousTarget != null) {
                                                    if (groupSwapHistory.size >= 5) {
                                                        groupSwapHistory.removeAt(0)
                                                    }
                                                    groupSwapHistory.add(previousTarget)
                                                }
                                                targetBitmap = committed
                                                resultBitmap = null
                                                manualTargetPins.clear()
                                                manualTargetFace = null
                                                runTargetScan(committed)
                                                statusText = "Pass #${groupSwapHistory.size} committed! Pick another face to multi-swap."
                                            } catch (ce: CancellationException) {
                                                throw ce
                                            } catch (t: Throwable) {
                                                errorMessage = t.message ?: "Failed to commit pass."
                                            } finally {
                                                isProcessing = false
                                            }
                                        }
                                    },
                                    modifier = Modifier.weight(1.3f),
                                    border = BorderStroke(1.dp, EmeraldOk.copy(alpha = 0.6f))
                                ) {
                                    Icon(Icons.Default.Layers, contentDescription = null, tint = EmeraldOk, modifier = Modifier.size(15.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Swap Next Face", fontSize = 11.sp, color = EmeraldOk)
                                }
                            }
                        }
                    }
                }
            }

            // ==================================================================
            // TAB 1: SAVED IDENTITIES VAULT
            // ==================================================================
            if (activeTab == 1) {
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(containerColor = CardBg),
                    border = BorderStroke(1.dp, BorderHairline),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text("Create Multi-Photo Identity (3–8 Photos)", fontWeight = FontWeight.SemiBold, fontSize = 15.sp, color = TextMain)
                        Text(
                            "Fusing 3–8 clear photos across angles averages their 512-D ArcFace vectors for dramatically sharper likeness.",
                            fontSize = 12.sp,
                            color = TextMuted
                        )
                        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(
                                enabled = !isProcessing && !isDownloading,
                                onClick = { sourcePicker.launch("image/*") },
                                modifier = Modifier.weight(1f),
                                colors = ButtonDefaults.buttonColors(containerColor = VioletAccent)
                            ) {
                                Icon(Icons.Default.AddAPhoto, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(modifier = Modifier.width(6.dp))
                                Text("Select Photos")
                            }
                            if (currentEmbedding != null && selectedProfileId == null) {
                                OutlinedButton(
                                    enabled = !isProcessing,
                                    onClick = { showSaveProfileDialog = true },
                                    border = BorderStroke(1.dp, VioletAccent)
                                ) {
                                    Icon(Icons.Default.BookmarkAdd, contentDescription = null, tint = VioletAccent, modifier = Modifier.size(18.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Save", color = TextMain)
                                }
                            }
                        }
                        if (sourceBitmaps.isNotEmpty() && coreModelsReady) {
                            OutlinedButton(
                                enabled = !isProcessing && !isDownloading,
                                onClick = { showManualSourcePinDialog = true },
                                modifier = Modifier.fillMaxWidth(),
                                border = BorderStroke(1.dp, AmberWarn)
                            ) {
                                Icon(Icons.Default.TouchApp, contentDescription = null, tint = AmberWarn, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(6.dp))
                                Text("Manual 5-Pin Source Photo (${sourceBitmaps.size} loaded)", fontSize = 12.sp, color = AmberWarn)
                            }
                        }
                    }
                }

                if (savedProfiles.isEmpty()) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(CardBg)
                            .border(1.dp, BorderHairline, RoundedCornerShape(14.dp))
                            .padding(24.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text("No saved identity profiles yet.", color = TextMuted, fontSize = 13.sp)
                    }
                } else {
                    savedProfiles.forEach { profile ->
                        val isSel = profile.id == selectedProfileId
                        val avatarBmp = remember(profile.id, profile.avatarBase64) { profile.decodeAvatarBitmap() }
                        val avatarImg = remember(avatarBmp) {
                            if (avatarBmp != null && !avatarBmp.isRecycled) avatarBmp.asImageBitmap() else null
                        }
                        Card(
                            modifier = Modifier.fillMaxWidth().clickable(enabled = !isProcessing) {
                                selectedProfileId = profile.id
                                currentEmbedding = profile.meanArcFaceEmbedding
                                currentAvatarBase64 = profile.avatarBase64
                                activeIdentityName = "${profile.name} (${profile.photoCount}p)"
                                sourceBitmaps.clear()
                                activeTab = 0
                            },
                            colors = CardDefaults.cardColors(containerColor = if (isSel) VioletTint.copy(alpha = 0.5f) else CardBg),
                            border = BorderStroke(1.dp, if (isSel) VioletAccent else BorderHairline),
                            shape = RoundedCornerShape(14.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth().padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(12.dp)
                            ) {
                                if (avatarImg != null) {
                                    Image(
                                        bitmap = avatarImg,
                                        contentDescription = profile.name,
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier.size(48.dp).clip(CircleShape).border(1.dp, VioletAccent, CircleShape)
                                    )
                                } else {
                                    Box(
                                        modifier = Modifier.size(48.dp).clip(CircleShape).background(ElevatedBg),
                                        contentAlignment = Alignment.Center
                                    ) { Icon(Icons.Default.Face, contentDescription = null, tint = VioletAccent) }
                                }

                                Column(modifier = Modifier.weight(1f)) {
                                    Text(profile.name, fontWeight = FontWeight.SemiBold, fontSize = 15.sp, color = TextMain)
                                    Text("${profile.photoCount} fused photo(s) • 512-D ArcFace", fontSize = 11.sp, color = TextMuted)
                                }

                                if (isSel) {
                                    Icon(Icons.Default.CheckCircle, contentDescription = "Active", tint = EmeraldOk)
                                }
                                IconButton(onClick = {
                                    savedProfiles = IdentityProfileStore.deleteProfile(context, profile.id)
                                    if (selectedProfileId == profile.id) {
                                        selectedProfileId = null
                                        currentEmbedding = null
                                        activeIdentityName = "No source identity selected"
                                    }
                                }) {
                                    Icon(Icons.Default.Delete, contentDescription = "Delete", tint = ErrorRed)
                                }
                            }
                        }
                    }
                }
            }

            // ==================================================================
            // TAB 2: OFFLINE NEURAL MODELS MANAGER
            // ==================================================================
            if (activeTab == 2) {
                val totalUsedMb = remember(modelsRefreshTick) { ModelDownloadManager.getTotalStorageMb(context) }

                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(containerColor = CardBg),
                    border = BorderStroke(1.dp, VioletAccent),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text("Offline ONNX Runtime Engine", fontWeight = FontWeight.SemiBold, fontSize = 15.sp, color = TextMain)
                        Text(
                            "Storage used: ${String.format(Locale.US, "%.1f", totalUsedMb)} MB • Official 512x512 emap.bin pre-bundled in APK assets • 4-Thread ARM64 CPU.",
                            fontSize = 12.sp,
                            color = TextMuted
                        )

                        if (isDownloading) {
                            Text(dlTitle, fontSize = 12.sp, fontWeight = FontWeight.Medium, color = TextMain)
                            LinearProgressIndicator(
                                progress = { dlProgress },
                                modifier = Modifier.fillMaxWidth().height(8.dp).clip(RoundedCornerShape(4.dp)),
                                color = VioletAccent,
                                trackColor = BorderHairline
                            )
                            Text(dlStats, fontSize = 11.sp, color = TextMuted)
                        } else {
                            Button(
                                enabled = !isProcessing,
                                onClick = {
                                    scope.launch {
                                        isDownloading = true
                                        errorMessage = null
                                        try {
                                            val res = ModelDownloadManager.downloadModels(context, ModelDownloadManager.ALL_MODELS) { title, dlMb, totMb, frac ->
                                                dlTitle = title
                                                dlProgress = frac
                                                dlStats = String.format(Locale.US, "%.1f MB / %.1f MB (%.0f%%)", dlMb, totMb, frac * 100f)
                                            }
                                            ModelDownloadManager.ALL_MODELS.forEach { pipeline.invalidateSession(it.id) }
                                            modelsRefreshTick++
                                            res.onSuccess {
                                                statusText = "All neural models verified!"
                                                if (sourceBitmaps.isNotEmpty() && currentEmbedding == null) extractSourceNow()
                                            }.onFailure { err -> errorMessage = err.message ?: "Download failed." }
                                        } catch (ce: CancellationException) {
                                            throw ce
                                        } catch (t: Throwable) {
                                            errorMessage = t.message ?: "Download failed."
                                        } finally {
                                            isDownloading = false
                                        }
                                    }
                                },
                                modifier = Modifier.fillMaxWidth(),
                                colors = ButtonDefaults.buttonColors(containerColor = VioletAccent)
                            ) {
                                Icon(Icons.Default.CloudDownload, contentDescription = null)
                                Spacer(modifier = Modifier.width(8.dp))
                                Text("Download / Verify All Models (~1.05 GB)")
                            }
                        }
                    }
                }

                ModelDownloadManager.ALL_MODELS.forEach { spec ->
                    val ready = remember(modelsRefreshTick) { ModelDownloadManager.isModelReady(context, spec) }
                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        colors = CardDefaults.cardColors(containerColor = CardBg),
                        border = BorderStroke(1.dp, if (ready) EmeraldOk.copy(alpha = 0.45f) else BorderHairline),
                        shape = RoundedCornerShape(14.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(12.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Icon(
                                imageVector = if (ready) Icons.Default.CheckCircle else Icons.Default.CloudDownload,
                                contentDescription = null,
                                tint = if (ready) EmeraldOk else AmberWarn
                            )
                            Column(modifier = Modifier.weight(1f)) {
                                Text(spec.title, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = TextMain)
                                Text("${spec.subtitle} • ~${spec.approxMb} MB", fontSize = 11.sp, color = TextMuted)
                            }
                            if (ready) {
                                IconButton(
                                    enabled = !isDownloading && !isProcessing,
                                    onClick = {
                                        pipeline.invalidateSession(spec.id)
                                        ModelDownloadManager.deleteModel(context, spec)
                                        modelsRefreshTick++
                                        statusText = "Deleted ${spec.fileName} and cleared RAM session."
                                    }
                                ) { Icon(Icons.Default.Delete, contentDescription = "Delete model", tint = TextMuted) }
                            } else {
                                TextButton(
                                    enabled = !isDownloading && !isProcessing,
                                    onClick = {
                                        scope.launch {
                                            isDownloading = true
                                            errorMessage = null
                                            try {
                                                val res = ModelDownloadManager.downloadModels(context, listOf(spec)) { title, dlMb, totMb, frac ->
                                                    dlTitle = title
                                                    dlProgress = frac
                                                    dlStats = String.format(Locale.US, "%.1f MB / %.1f MB (%.0f%%)", dlMb, totMb, frac * 100f)
                                                }
                                                pipeline.invalidateSession(spec.id)
                                                modelsRefreshTick++
                                                res.onSuccess {
                                                    statusText = "${spec.fileName} ready."
                                                }.onFailure { err -> errorMessage = err.message ?: "Download failed." }
                                            } catch (ce: CancellationException) {
                                                throw ce
                                            } catch (t: Throwable) {
                                                errorMessage = t.message ?: "Download failed."
                                            } finally {
                                                isDownloading = false
                                            }
                                        }
                                    }
                                ) { Text("Get", color = VioletAccent) }
                            }
                        }
                    }
                }
            }
        }
    }

    // Dialog: Multi-Photo Manual 5-Point Pinning for Stylized Source Photos
    if (showManualSourcePinDialog && sourceBitmaps.isNotEmpty()) {
        var selectedSrcIdx by remember { mutableIntStateOf(0) }
        val safeIdx = selectedSrcIdx.coerceIn(0, sourceBitmaps.lastIndex)
        val srcBmp = sourceBitmaps[safeIdx]
        val srcPins = remember(safeIdx) { mutableStateListOf<Pair<Float, Float>>() }

        AlertDialog(
            onDismissRequest = { showManualSourcePinDialog = false },
            containerColor = CardBg,
            title = { Text("Pin Stylized / Animated Source", color = TextMain, fontSize = 16.sp) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (sourceBitmaps.size > 1) {
                        Row(
                            modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            sourceBitmaps.forEachIndexed { idx, thumb ->
                                val thumbImg = remember(thumb) {
                                    if (!thumb.isRecycled) thumb.asImageBitmap() else null
                                }
                                if (thumbImg != null) {
                                    Image(
                                        bitmap = thumbImg,
                                        contentDescription = "Source ${idx + 1}",
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier
                                            .size(44.dp)
                                            .clip(RoundedCornerShape(8.dp))
                                            .border(
                                                width = if (idx == safeIdx) 2.dp else 1.dp,
                                                color = if (idx == safeIdx) VioletAccent else BorderHairline,
                                                shape = RoundedCornerShape(8.dp)
                                            )
                                            .clickable { selectedSrcIdx = idx }
                                    )
                                }
                            }
                        }
                    }

                    Text(
                        text = if (srcPins.size < 5) PIN_STEPS[srcPins.size] else "5 points ready! Drag any pin to fine-tune.",
                        fontSize = 12.sp,
                        color = if (srcPins.size == 5) EmeraldOk else AmberWarn
                    )
                    if (!srcBmp.isRecycled) {
                        InteractiveTargetCanvas(
                            bitmap = srcBmp,
                            detectedFaces = emptyList(),
                            selectedFaceIndex = 0,
                            onSelectFace = {},
                            manualMode = true,
                            manualPins = srcPins,
                            onAddPin = { x, y -> if (srcPins.size < 5) srcPins.add(Pair(x, y)) },
                            onMovePin = { idx, nx, ny -> if (idx in srcPins.indices) srcPins[idx] = Pair(nx, ny) },
                            modifier = Modifier.height(250.dp)
                        )
                    }
                }
            },
            confirmButton = {
                TextButton(
                    enabled = srcPins.size == 5 && !isProcessing,
                    onClick = {
                        val manual = FaceAligner.createFromManualPoints(srcPins.toList())
                        showManualSourcePinDialog = false
                        scope.launch {
                            isProcessing = true
                            errorMessage = null
                            statusText = "Extracting 512-D ArcFace identity from pinned source..."
                            try {
                                val res = pipeline.extractSingleFaceEmbeddingFromManual(srcBmp, manual)
                                res.onSuccess { ex ->
                                    currentEmbedding = ex.meanEmbedding
                                    currentAvatarBase64 = ex.avatarBase64
                                    activeIdentityName = "Manual Pinned Source (Photo #${safeIdx + 1})"
                                    statusText = "Pinned source identity extracted!"
                                }.onFailure { err ->
                                    errorMessage = err.message ?: "Failed to extract pinned source."
                                }
                            } catch (ce: CancellationException) {
                                throw ce
                            } catch (t: Throwable) {
                                errorMessage = t.message ?: "Failed to extract pinned source."
                            } finally {
                                isProcessing = false
                            }
                        }
                    }
                ) { Text("Extract Identity", color = VioletAccent) }
            },
            dismissButton = {
                TextButton(onClick = {
                    if (srcPins.isNotEmpty()) srcPins.clear() else showManualSourcePinDialog = false
                }) { Text(if (srcPins.isNotEmpty()) "Reset" else "Cancel", color = TextMuted) }
            }
        )
    }

    // Dialog: Save Profile
    if (showSaveProfileDialog) {
        AlertDialog(
            onDismissRequest = { showSaveProfileDialog = false },
            containerColor = CardBg,
            title = { Text("Save Identity Profile", color = TextMain) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Saves the 512-D mean ArcFace embedding & face avatar locally.", fontSize = 12.sp, color = TextMuted)
                    OutlinedTextField(
                        value = newProfileName,
                        onValueChange = { newProfileName = it },
                        label = { Text("Profile Name") },
                        singleLine = true
                    )
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    val emb = currentEmbedding ?: return@TextButton
                    try {
                        val saved = IdentityProfileStore.saveProfile(
                            context = context,
                            name = newProfileName,
                            photoCount = sourceBitmaps.size.coerceAtLeast(1),
                            meanEmbedding = emb,
                            avatarBase64 = currentAvatarBase64
                        )
                        savedProfiles = IdentityProfileStore.loadProfiles(context)
                        selectedProfileId = saved.id
                        activeIdentityName = "${saved.name} (${saved.photoCount}p)"
                        sourceBitmaps.clear()
                        newProfileName = ""
                        showSaveProfileDialog = false
                    } catch (t: Throwable) {
                        errorMessage = t.message ?: "Failed to save profile."
                    }
                }) { Text("Save", color = VioletAccent) }
            },
            dismissButton = {
                TextButton(onClick = { showSaveProfileDialog = false }) { Text("Cancel", color = TextMuted) }
            }
        )
    }
}

@Composable
private fun SliderRow(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    suffix: String = "%",
    asPercent: Boolean = true,
    onChange: (Float) -> Unit
) {
    val display = if (asPercent) "${(value * 100f).roundToInt()}$suffix" else "${value.roundToInt()}$suffix"
    Column {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, fontSize = 11.sp, color = TextMuted)
            Text(display, fontSize = 11.sp, fontWeight = FontWeight.SemiBold, color = TextMain)
        }
        Slider(
            value = value,
            onValueChange = onChange,
            valueRange = range,
            colors = SliderDefaults.colors(thumbColor = VioletAccent, activeTrackColor = VioletAccent)
        )
    }
}

private suspend fun saveBitmapToGallery(context: Context, bitmap: Bitmap): Uri? = withContext(Dispatchers.IO) {
    try {
        if (bitmap.isRecycled) return@withContext null
        val filename = "FaceForge_Studio_${System.currentTimeMillis()}.png"
        val resolver = context.contentResolver
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, filename)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/png")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/FaceForgeNord4")
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
        }
        val imageUri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, contentValues)
            ?: return@withContext null

        resolver.openOutputStream(imageUri)?.use { outStream ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, outStream)
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            contentValues.clear()
            contentValues.put(MediaStore.MediaColumns.IS_PENDING, 0)
            resolver.update(imageUri, contentValues, null, null)
        }
        imageUri
    } catch (_: Throwable) {
        null
    }
}

private suspend fun shareBitmap(context: Context, bitmap: Bitmap) {
    val shareUri = withContext(Dispatchers.IO) {
        try {
            if (bitmap.isRecycled) return@withContext null
            val dir = File(context.cacheDir, "shared_swaps").apply { if (!exists()) mkdirs() }
            val file = File(dir, "FaceForge_Share_${System.currentTimeMillis()}.png")
            FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
            FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        } catch (_: Throwable) {
            null
        }
    }
    if (shareUri != null) {
        try {
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "image/png"
                putExtra(Intent.EXTRA_STREAM, shareUri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            context.startActivity(Intent.createChooser(intent, "Share Swapped Photo"))
        } catch (_: Throwable) {
            Toast.makeText(context, "Could not launch share sheet", Toast.LENGTH_SHORT).show()
        }
    } else {
        Toast.makeText(context, "Could not prepare image for sharing", Toast.LENGTH_SHORT).show()
    }
}
