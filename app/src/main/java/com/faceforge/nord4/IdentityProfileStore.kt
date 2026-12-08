package com.faceforge.nord4

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.UUID

data class IdentityProfile(
    val id: String,
    val name: String,
    val photoCount: Int,
    val meanArcFaceEmbedding: FloatArray,
    val avatarBase64: String? = null
) {
    fun decodeAvatarBitmap(): Bitmap? {
        if (avatarBase64.isNullOrEmpty()) return null
        return try {
            val bytes = Base64.decode(avatarBase64, Base64.DEFAULT)
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        } catch (_: Exception) {
            null
        }
    }
}

object IdentityProfileStore {

    private fun storeFile(context: Context): File = File(context.filesDir, "identity_profiles_v1.json")

    fun encodeAvatarThumbnail(faceCrop112: Bitmap?): String? {
        if (faceCrop112 == null) return null
        return try {
            val scaled = Bitmap.createScaledBitmap(faceCrop112, 112, 112, true)
            val baos = ByteArrayOutputStream()
            scaled.compress(Bitmap.CompressFormat.JPEG, 82, baos)
            if (scaled != faceCrop112) scaled.recycle()
            Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
        } catch (_: Exception) {
            null
        }
    }

    fun loadProfiles(context: Context): List<IdentityProfile> {
        val file = storeFile(context)
        if (!file.exists()) return emptyList()
        return try {
            val root = JSONArray(file.readText(Charsets.UTF_8))
            val list = mutableListOf<IdentityProfile>()
            for (i in 0 until root.length()) {
                val obj = root.getJSONObject(i)
                val embJson = obj.getJSONArray("embedding")
                if (embJson.length() == 512) {
                    val vec = FloatArray(512) { idx -> embJson.getDouble(idx).toFloat() }
                    list.add(
                        IdentityProfile(
                            id = obj.getString("id"),
                            name = obj.getString("name"),
                            photoCount = obj.optInt("photoCount", 1),
                            meanArcFaceEmbedding = vec,
                            avatarBase64 = obj.optString("avatarBase64", "").ifEmpty { null }
                        )
                    )
                }
            }
            list
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun saveProfile(
        context: Context,
        name: String,
        photoCount: Int,
        meanEmbedding: FloatArray,
        avatarBase64: String?
    ): IdentityProfile {
        val current = loadProfiles(context).toMutableList()
        val newProfile = IdentityProfile(
            id = UUID.randomUUID().toString(),
            name = name.trim().ifEmpty { "Identity #${current.size + 1}" },
            photoCount = photoCount,
            meanArcFaceEmbedding = meanEmbedding,
            avatarBase64 = avatarBase64
        )
        current.add(0, newProfile)
        persist(context, current)
        return newProfile
    }

    fun deleteProfile(context: Context, id: String): List<IdentityProfile> {
        val updated = loadProfiles(context).filterNot { it.id == id }
        persist(context, updated)
        return updated
    }

    private fun persist(context: Context, profiles: List<IdentityProfile>) {
        val arr = JSONArray()
        for (p in profiles) {
            val embArr = JSONArray()
            for (v in p.meanArcFaceEmbedding) embArr.put(v.toDouble())
            val obj = JSONObject().apply {
                put("id", p.id)
                put("name", p.name)
                put("photoCount", p.photoCount)
                put("embedding", embArr)
                if (!p.avatarBase64.isNullOrEmpty()) put("avatarBase64", p.avatarBase64)
            }
            arr.put(obj)
        }
        storeFile(context).writeText(arr.toString(), Charsets.UTF_8)
    }
}
