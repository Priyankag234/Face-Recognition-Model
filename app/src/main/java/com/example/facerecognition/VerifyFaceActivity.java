package com.example.facerecognition;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.List;

public class VerifyFaceActivity extends AppCompatActivity {
    private static final String TAG = "VerifyFaceActivity";
    private static final int CAMERA_REQUEST_CODE = 201;
    private static final int CAMERA_INTENT_CODE = 202;
    private FaceSpoofingHelper spoofHelper;

    private FaceEmbeddingHelper faceHelper;
    private ImageView imgVerifyPreview;
    private Button btnVerifyCapture;
    private TextView tvResult;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_verify_face);

        imgVerifyPreview = findViewById(R.id.imgVerifyPreview);
        btnVerifyCapture = findViewById(R.id.btnVerifyCapture);
        tvResult = findViewById(R.id.tvResult);

        tvResult.setText("Ready to verify face");

        // Initialize face helper
        try {
            faceHelper = new FaceEmbeddingHelper(this);
            spoofHelper = new FaceSpoofingHelper(this);



        } catch (Exception e) {
            Log.e(TAG, "Failed to load model: " + e.getMessage(), e);
            tvResult.setText("Error: Failed to load AI model");
            btnVerifyCapture.setEnabled(false);
            return;
        }

        btnVerifyCapture.setOnClickListener(v -> checkCameraPermission());
    }

    private void checkCameraPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(
                    this,
                    new String[]{Manifest.permission.CAMERA},
                    CAMERA_REQUEST_CODE
            );
        } else {
            openCamera();
        }
    }

    private void openCamera() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        startActivityForResult(intent, CAMERA_INTENT_CODE);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode,
                                           @NonNull String[] permissions,
                                           @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);

        if (requestCode == CAMERA_REQUEST_CODE) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                openCamera();
            } else {
                Toast.makeText(this, "Camera permission denied", Toast.LENGTH_SHORT).show();
            }
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);

        if (requestCode == CAMERA_INTENT_CODE && resultCode == RESULT_OK && data != null) {
            Bitmap photo = (Bitmap) data.getExtras().get("data");
            if (photo != null) {
                imgVerifyPreview.setImageBitmap(photo);
                detectFace(photo);
                tvResult.setText("Processing face...");
            }
        }
    }

    private void detectFace(Bitmap bitmap) {
        InputImage image = InputImage.fromBitmap(bitmap, 0);

        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .build();

        FaceDetector detector = FaceDetection.getClient(options);

        detector.process(image)
                .addOnSuccessListener(faces -> {
                    if (faces.isEmpty()) {
                        tvResult.setText("No face detected ❌");
                        return;
                    }

                    Face face = faces.get(0);
                    android.graphics.Rect box = face.getBoundingBox();

                    // Add margin
                    int margin = 30;
                    int x = Math.max(0, box.left - margin);
                    int y = Math.max(0, box.top - margin);
                    int w = Math.min(box.width() + 2 * margin, bitmap.getWidth() - x);
                    int h = Math.min(box.height() + 2 * margin, bitmap.getHeight() - y);

                    if (w <= 0 || h <= 0) {
                        tvResult.setText("Face crop failed ❌");
                        return;
                    }

                    Bitmap faceBitmap = Bitmap.createBitmap(bitmap, x, y, w, h);
                    verifyFace(faceBitmap);
                })
                .addOnFailureListener(e -> {
                    tvResult.setText("Face detection failed ❌");
                    Log.e(TAG, "Face detection error", e);
                });
    }

    private void verifyFace(Bitmap faceBitmap) {
        File root = new File(getExternalFilesDir(null), "faces");

        if (!root.exists() || !root.isDirectory()) {
            tvResult.setText("No registered faces found ❌");
            return;
        }

        try {
            boolean isLive = spoofHelper.isLiveFace(faceBitmap);
            if (!isLive) {
                Toast.makeText(this,
                        "⚠️ Liveness unclear. Please blink or move face slightly",
                        Toast.LENGTH_SHORT).show();
                // Allow registration
            }


            float[] capturedEmbedding = faceHelper.getEmbedding(faceBitmap);

            if (capturedEmbedding == null || capturedEmbedding.length == 0) {
                tvResult.setText("Failed to extract face features ❌");
                return;
            }

            Log.d(TAG, "Captured embedding size: " + capturedEmbedding.length);

            // Normalize
            normalizeVector(capturedEmbedding);

            // Scan all registered persons
            File[] personDirs = root.listFiles();
            if (personDirs == null || personDirs.length == 0) {
                tvResult.setText("No registered persons found ❌");
                return;
            }

            Log.d(TAG, "Found " + personDirs.length + " registered persons");

            String bestMatch = null;
            double bestSimilarity = -1.0;
            double threshold = 0.65;


            for (File personDir : personDirs) {
                if (!personDir.isDirectory()) continue;

                float[] avgEmbedding = getAverageEmbeddingForPerson(personDir);
                if (avgEmbedding == null) continue;

                double similarity = cosineSimilarity(capturedEmbedding, avgEmbedding);

                Log.d(TAG, "Similarity with " + personDir.getName() + ": " +
                        String.format("%.4f", similarity));

                if (similarity > bestSimilarity) {
                    bestSimilarity = similarity;
                    bestMatch = personDir.getName();
                }
            }

            // Show result
            if (bestMatch != null && bestSimilarity > threshold) {
                tvResult.setText(String.format("✅ MATCHED: %s (%.1f%%)",
                        bestMatch, bestSimilarity * 100));
                Log.d(TAG, "✅ MATCH FOUND: " + bestMatch + " (" + (bestSimilarity * 100) + "%)");
            } else if (bestMatch != null) {
                tvResult.setText(String.format("❌ NO MATCH (closest: %s, %.1f%%)",
                        bestMatch, bestSimilarity * 100));
                Log.d(TAG, "❌ No match - closest was " + bestMatch + " (" + (bestSimilarity * 100) + "%)");
            } else {
                tvResult.setText("❌ FACE NOT RECOGNIZED");
            }

        } catch (Exception e) {
            Log.e(TAG, "Verification error", e);
            tvResult.setText("Verification failed");
        }
    }

    private float[] getAverageEmbeddingForPerson(File personDir) {
        File[] embeddingFiles = personDir.listFiles((dir, name) ->
                name.endsWith(".txt") && name.startsWith("embedding_"));

        if (embeddingFiles == null || embeddingFiles.length == 0) {
            return null;
        }

        List<float[]> embeddings = new ArrayList<>();

        // Read all embeddings for this person
        for (File file : embeddingFiles) {
            try {
                float[] embedding = readEmbedding(file);
                if (embedding != null && embedding.length > 0) {
                    normalizeVector(embedding);
                    embeddings.add(embedding);
                }
            } catch (Exception e) {
                Log.e(TAG, "Error reading embedding: " + file.getName(), e);
            }
        }

        if (embeddings.isEmpty()) {
            return null;
        }

        // Calculate average
        int embeddingSize = embeddings.get(0).length;
        float[] sumEmbedding = new float[embeddingSize];

        for (float[] embedding : embeddings) {
            for (int i = 0; i < embeddingSize; i++) {
                sumEmbedding[i] += embedding[i];
            }
        }

        float[] avgEmbedding = new float[embeddingSize];
        for (int i = 0; i < embeddingSize; i++) {
            avgEmbedding[i] = sumEmbedding[i] / embeddings.size();
        }

        normalizeVector(avgEmbedding);
        return avgEmbedding;
    }

    private float[] readEmbedding(File file) throws Exception {
        List<Float> values = new ArrayList<>();

        try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
            String line;
            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.startsWith("#") || line.isEmpty()) {
                    continue;
                }
                try {
                    values.add(Float.parseFloat(line));
                } catch (NumberFormatException e) {
                    // Skip invalid lines
                }
            }
        }

        float[] embedding = new float[values.size()];
        for (int i = 0; i < values.size(); i++) {
            embedding[i] = values.get(i);
        }

        return embedding;
    }

    private void normalizeVector(float[] vector) {
        float sum = 0.0f;
        for (float value : vector) {
            sum += value * value;
        }

        float norm = (float) Math.sqrt(sum);
        if (norm > 0.0001f) {
            for (int i = 0; i < vector.length; i++) {
                vector[i] = vector[i] / norm;
            }
        }
    }

    private double cosineSimilarity(float[] a, float[] b) {
        if (a.length != b.length) {
            return 0.0;
        }

        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;

        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }

        if (normA < 0.0001 || normB < 0.0001) {
            return 0.0;
        }

        double similarity = dot / (Math.sqrt(normA) * Math.sqrt(normB));

        // Clamp to [-1, 1]
        if (similarity > 1.0) similarity = 1.0;
        if (similarity < -1.0) similarity = -1.0;

        return similarity;
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (faceHelper != null) {
            faceHelper.close();
        }
        if (spoofHelper != null) {
            spoofHelper.close();
        }

    }
}