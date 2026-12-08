package com.faceforge.nord4

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt

@Composable
fun BeforeAfterSplitPreview(
    originalBitmap: Bitmap,
    swappedBitmap: Bitmap,
    modifier: Modifier = Modifier
) {
    if (originalBitmap.isRecycled || swappedBitmap.isRecycled) return
    if (swappedBitmap.width <= 0 || swappedBitmap.height <= 0) return

    val origImg = remember(originalBitmap) { originalBitmap.asImageBitmap() }
    val swapImg = remember(swappedBitmap) { swappedBitmap.asImageBitmap() }
    var splitFraction by remember(swappedBitmap) { mutableFloatStateOf(0.5f) }
    var showDivider by remember(swappedBitmap) { mutableStateOf(true) }
    var boxSize by remember { mutableStateOf(IntSize.Zero) }

    Box(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = 280.dp, max = 460.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(Color(0xFF09090B))
            .border(1.dp, Color(0xFF27272A), RoundedCornerShape(16.dp))
            .onSizeChanged { boxSize = it }
            .pointerInput(swappedBitmap) {
                detectHorizontalDragGestures { change, dragAmount ->
                    change.consume()
                    showDivider = true
                    if (boxSize.width > 0) {
                        splitFraction = (splitFraction + dragAmount / boxSize.width.toFloat()).coerceIn(0.02f, 0.98f)
                    }
                }
            }
            .pointerInput(swappedBitmap) {
                detectTapGestures(
                    onDoubleTap = { showDivider = !showDivider },
                    onTap = { tap ->
                        if (boxSize.width > 0) {
                            showDivider = true
                            splitFraction = (tap.x / boxSize.width.toFloat()).coerceIn(0.02f, 0.98f)
                        }
                    }
                )
            }
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            if (originalBitmap.isRecycled || swappedBitmap.isRecycled) return@Canvas
            val bmpW = swappedBitmap.width.toFloat()
            val bmpH = swappedBitmap.height.toFloat()
            if (bmpW <= 0f || bmpH <= 0f) return@Canvas

            val scale = min(size.width / bmpW, size.height / bmpH)
            val drawW = (bmpW * scale).roundToInt()
            val drawH = (bmpH * scale).roundToInt()
            val offsetX = ((size.width - drawW) / 2f).roundToInt()
            val offsetY = ((size.height - drawH) / 2f).roundToInt()

            val dstOffset = IntOffset(offsetX, offsetY)
            val dstSize = IntSize(drawW, drawH)

            if (!showDivider) {
                drawImage(
                    image = swapImg,
                    dstOffset = dstOffset,
                    dstSize = dstSize,
                    filterQuality = FilterQuality.High
                )
                return@Canvas
            }

            val dividerX = size.width * splitFraction

            clipRect(left = 0f, top = 0f, right = dividerX, bottom = size.height) {
                drawImage(
                    image = origImg,
                    dstOffset = dstOffset,
                    dstSize = dstSize,
                    filterQuality = FilterQuality.High
                )
            }

            clipRect(left = dividerX, top = 0f, right = size.width, bottom = size.height) {
                drawImage(
                    image = swapImg,
                    dstOffset = dstOffset,
                    dstSize = dstSize,
                    filterQuality = FilterQuality.High
                )
            }

            drawLine(
                color = Color.White.copy(alpha = 0.88f),
                start = Offset(dividerX, 0f),
                end = Offset(dividerX, size.height),
                strokeWidth = 3f
            )
            val handleCenter = Offset(dividerX, size.height / 2f)
            drawCircle(color = Color(0xCC09090B), radius = 24f, center = handleCenter)
            drawCircle(color = Color.White.copy(alpha = 0.9f), radius = 24f, center = handleCenter, style = Stroke(2.5f))
            drawLine(Color.White, Offset(dividerX - 10f, handleCenter.y), Offset(dividerX - 4f, handleCenter.y - 6f), 2.5f)
            drawLine(Color.White, Offset(dividerX - 10f, handleCenter.y), Offset(dividerX - 4f, handleCenter.y + 6f), 2.5f)
            drawLine(Color.White, Offset(dividerX + 10f, handleCenter.y), Offset(dividerX + 4f, handleCenter.y - 6f), 2.5f)
            drawLine(Color.White, Offset(dividerX + 10f, handleCenter.y), Offset(dividerX + 4f, handleCenter.y + 6f), 2.5f)
        }

        if (showDivider) {
            Box(
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(10.dp)
                    .clip(CircleShape)
                    .background(Color(0xB309090B))
                    .border(1.dp, Color(0x33FFFFFF), CircleShape)
                    .padding(horizontal = 10.dp, vertical = 4.dp)
            ) {
                Text("ORIGINAL", fontSize = 10.sp, fontWeight = FontWeight.SemiBold, color = Color(0xFFD4D4D8))
            }
            Box(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(10.dp)
                    .clip(CircleShape)
                    .background(Color(0xCC2E1065))
                    .border(1.dp, Color(0xFF8B5CF6), CircleShape)
                    .padding(horizontal = 10.dp, vertical = 4.dp)
            ) {
                Text("FORGED HD", fontSize = 10.sp, fontWeight = FontWeight.SemiBold, color = Color.White)
            }
        } else {
            Box(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(10.dp)
                    .clip(CircleShape)
                    .background(Color(0xB309090B))
                    .padding(horizontal = 10.dp, vertical = 4.dp)
            ) {
                Text("DOUBLE-TAP FOR SPLIT", fontSize = 10.sp, color = Color.White)
            }
        }
    }
}

@Composable
fun InteractiveTargetCanvas(
    bitmap: Bitmap,
    detectedFaces: List<DetectedFaceLandmarks>,
    selectedFaceIndex: Int,
    onSelectFace: (Int) -> Unit,
    manualMode: Boolean,
    manualPins: List<Pair<Float, Float>>,
    onAddPin: (Float, Float) -> Unit,
    onMovePin: (Int, Float, Float) -> Unit,
    onPinDragActive: (Boolean) -> Unit = {},
    modifier: Modifier = Modifier
) {
    if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) return

    val imgBitmap = remember(bitmap) { bitmap.asImageBitmap() }
    var boxSize by remember { mutableStateOf(IntSize.Zero) }
    var draggingPinIndex by remember { mutableIntStateOf(-1) }

    val latestManualMode by rememberUpdatedState(manualMode)
    val latestPins by rememberUpdatedState(manualPins)
    val latestFaces by rememberUpdatedState(detectedFaces)
    val latestOnAddPin by rememberUpdatedState(onAddPin)
    val latestOnMovePin by rememberUpdatedState(onMovePin)
    val latestOnSelectFace by rememberUpdatedState(onSelectFace)
    val latestOnPinDragActive by rememberUpdatedState(onPinDragActive)

    Box(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = 280.dp, max = 460.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(Color(0xFF09090B))
            .border(1.dp, Color(0xFF27272A), RoundedCornerShape(16.dp))
            .onSizeChanged { boxSize = it }
            .pointerInput(bitmap) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Initial)
                    val bw = boxSize.width.toFloat()
                    val bh = boxSize.height.toFloat()
                    if (bw <= 0f || bh <= 0f || bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) {
                        return@awaitEachGesture
                    }

                    val scale = min(bw / bitmap.width, bh / bitmap.height)
                    if (scale <= 0f) return@awaitEachGesture
                    val ox = (bw - bitmap.width * scale) / 2f
                    val oy = (bh - bitmap.height * scale) / 2f

                    fun toImageCoords(pos: Offset): Pair<Float, Float> {
                        val ix = ((pos.x - ox) / scale).coerceIn(0f, (bitmap.width - 1).coerceAtLeast(0).toFloat())
                        val iy = ((pos.y - oy) / scale).coerceIn(0f, (bitmap.height - 1).coerceAtLeast(0).toFloat())
                        return Pair(ix, iy)
                    }

                    if (latestManualMode) {
                        var hitIdx = -1
                        var bestDist = 64f
                        latestPins.forEachIndexed { idx, (px, py) ->
                            val sx = ox + px * scale
                            val sy = oy + py * scale
                            val d = hypot((down.position.x - sx).toDouble(), (down.position.y - sy).toDouble()).toFloat()
                            if (d < bestDist) {
                                bestDist = d
                                hitIdx = idx
                            }
                        }

                        if (hitIdx >= 0) {
                            draggingPinIndex = hitIdx
                            latestOnPinDragActive(true)
                            down.consume()
                            try {
                                while (true) {
                                    val event = awaitPointerEvent(PointerEventPass.Initial)
                                    val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                    if (!change.pressed) {
                                        change.consume()
                                        break
                                    }
                                    change.consume()
                                    val (nx, ny) = toImageCoords(change.position)
                                    latestOnMovePin(hitIdx, nx, ny)
                                }
                            } finally {
                                draggingPinIndex = -1
                                latestOnPinDragActive(false)
                            }
                        } else {
                            var movedTooFar = false
                            var lastPos = down.position
                            while (true) {
                                val event = awaitPointerEvent(PointerEventPass.Main)
                                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                lastPos = change.position
                                if (hypot((lastPos.x - down.position.x).toDouble(), (lastPos.y - down.position.y).toDouble()) > 24.0) {
                                    movedTooFar = true
                                }
                                if (!change.pressed) break
                            }
                            if (!movedTooFar && latestPins.size < 5) {
                                val (ix, iy) = toImageCoords(lastPos)
                                latestOnAddPin(ix, iy)
                            }
                        }
                    } else if (latestFaces.size > 1) {
                        var movedTooFar = false
                        var lastPos = down.position
                        while (true) {
                            val event = awaitPointerEvent(PointerEventPass.Main)
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            lastPos = change.position
                            if (hypot((lastPos.x - down.position.x).toDouble(), (lastPos.y - down.position.y).toDouble()) > 24.0) {
                                movedTooFar = true
                            }
                            if (!change.pressed) break
                        }
                        if (!movedTooFar) {
                            val (ix, iy) = toImageCoords(lastPos)
                            val hit = latestFaces.indexOfFirst { it.boundingBox.contains(ix, iy) }
                            if (hit >= 0) latestOnSelectFace(hit)
                        }
                    }
                }
            },
        contentAlignment = Alignment.Center
    ) {
        Image(
            bitmap = imgBitmap,
            contentDescription = "Target Image",
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize()
        )

        if (boxSize.width > 0 && boxSize.height > 0) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) return@Canvas
                val scale = min(size.width / bitmap.width, size.height / bitmap.height)
                val ox = (size.width - bitmap.width * scale) / 2f
                val oy = (size.height - bitmap.height * scale) / 2f

                if (manualMode) {
                    if (manualPins.size >= 2) {
                        val p0 = Offset(ox + manualPins[0].first * scale, oy + manualPins[0].second * scale)
                        val p1 = Offset(ox + manualPins[1].first * scale, oy + manualPins[1].second * scale)
                        drawLine(Color.Cyan.copy(alpha = 0.45f), p0, p1, strokeWidth = 2f)
                    }
                    if (manualPins.size == 5) {
                        val p3 = Offset(ox + manualPins[3].first * scale, oy + manualPins[3].second * scale)
                        val p4 = Offset(ox + manualPins[4].first * scale, oy + manualPins[4].second * scale)
                        drawLine(Color(0xFFF43F5E).copy(alpha = 0.45f), p3, p4, strokeWidth = 2f)
                    }

                    manualPins.forEachIndexed { idx, (px, py) ->
                        val center = Offset(ox + px * scale, oy + py * scale)
                        val pinColor = when (idx) {
                            0, 1 -> Color(0xFF22D3EE)
                            2 -> Color(0xFFF59E0B)
                            else -> Color(0xFFF43F5E)
                        }
                        val isDragging = idx == draggingPinIndex
                        val outerR = if (isDragging) 22f else 14f
                        drawCircle(Color(0xCC09090B), radius = outerR, center = center)
                        drawCircle(pinColor, radius = outerR, center = center, style = Stroke(width = 3f))
                        drawCircle(pinColor, radius = 4.5f, center = center)
                    }
                } else {
                    detectedFaces.forEachIndexed { idx, face ->
                        val isSel = idx == selectedFaceIndex
                        val left = ox + face.boundingBox.left * scale
                        val top = oy + face.boundingBox.top * scale
                        val w = face.boundingBox.width() * scale
                        val h = face.boundingBox.height() * scale
                        drawRect(
                            color = if (isSel) Color(0xFF10B981) else Color.White.copy(alpha = 0.40f),
                            topLeft = Offset(left, top),
                            size = Size(w, h),
                            style = Stroke(width = if (isSel) 4.5f else 2f)
                        )
                    }
                }
            }
        }
    }
}
