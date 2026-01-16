package com.example.facerecognition;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.widget.Button;
import android.widget.EditText;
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

import java.io.File;
import java.io.FileOutputStream;
import java.util.Date;

public class AddFaceActivity extends AppCompatActivity {
    private static final String TAG = "AddFaceActivity";
    private static final int CAMERA_REQUEST_CODE = 100;
    private static final int CAMERA_INTENT_CODE = 101;
    private FaceSpoofingHelper spoofHelper;

    private FaceDetector faceDetector;
    private FaceEmbeddingHelper faceHelper;
    private int captureCount = 0;

    private EditText etPersonName;
    private Button btnCaptureFace;
    private ImageView imgPreview;
    private TextView tvCount;

    @Override
    protected void onCreate(Bundle savedInstanceState) {

        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_add_face);

        // Initialize face detector
        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .build();
        faceDetector = FaceDetection.getClient(options);

        // Initialize face embedding helper
        try {
            faceHelper = new FaceEmbeddingHelper(this);
            spoofHelper = new FaceSpoofingHelper(this);

        } catch (Exception e) {
            Log.e(TAG, "Failed to initialize FaceEmbeddingHelper: " + e.getMessage(), e);
            Toast.makeText(this, "Failed to load AI model", Toast.LENGTH_LONG).show();
            finish();
            return;
        }

        // Initialize views
        etPersonName = findViewById(R.id.etPersonName);
        btnCaptureFace = findViewById(R.id.btnCaptureFace);
        imgPreview = findViewById(R.id.imgPreview);
        tvCount = findViewById(R.id.tvCount);

        tvCount.setText("Captured: 0 / 10");

        btnCaptureFace.setOnClickListener(v -> {
            String name = etPersonName.getText().toString().trim();
            if (name.isEmpty()) {
                Toast.makeText(this, "Please enter name", Toast.LENGTH_SHORT).show();
            } else if (captureCount >= 10) {
                Toast.makeText(this, "Already captured 10 faces", Toast.LENGTH_SHORT).show();
            } else {
                checkCameraPermission();
            }
        });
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
        Intent cameraIntent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        startActivityForResult(cameraIntent, CAMERA_INTENT_CODE);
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
                imgPreview.setImageBitmap(photo);
                detectFace(photo);
            } else {
                Toast.makeText(this, "Failed to capture image", Toast.LENGTH_SHORT).show();
            }
        }
    }

    private void detectFace(Bitmap bitmap) {
        InputImage image = InputImage.fromBitmap(bitmap, 0);

        faceDetector.process(image)
                .addOnSuccessListener(faces -> {
                    if (faces.isEmpty()) {
                        Toast.makeText(this, "No face detected", Toast.LENGTH_SHORT).show();
                        return;
                    }

                    Face face = faces.get(0);
                    android.graphics.Rect box = face.getBoundingBox();

                    // Add margin around face
                    int margin = 30;
                    int x = Math.max(0, box.left - margin);
                    int y = Math.max(0, box.top - margin);
                    int w = Math.min(box.width() + 2 * margin, bitmap.getWidth() - x);
                    int h = Math.min(box.height() + 2 * margin, bitmap.getHeight() - y);

                    if (w <= 0 || h <= 0) {
                        Toast.makeText(this, "Face crop failed", Toast.LENGTH_SHORT).show();
                        return;
                    }

                    Bitmap faceBitmap = Bitmap.createBitmap(bitmap, x, y, w, h);
                    processFace(faceBitmap);
                })
                .addOnFailureListener(e -> {
                    Toast.makeText(this, "Face detection failed", Toast.LENGTH_SHORT).show();
                    Log.e(TAG, "Face detection error", e);
                });
    }

    private void processFace(Bitmap faceBitmap) {
        try {
            boolean isLive = spoofHelper.isLiveFace(faceBitmap);

            if (!isLive) {
                Toast.makeText(this, "❌ Spoof detected! Use a real face.", Toast.LENGTH_LONG).show();
                return;
            }

            float[] embedding = faceHelper.getEmbedding(faceBitmap);

            if (embedding == null || embedding.length == 0) {
                Toast.makeText(this, "Failed to generate embedding", Toast.LENGTH_SHORT).show();
                return;
            }

            Log.d(TAG, "Generated embedding of size: " + embedding.length);

            // Save embedding
            saveEmbedding(embedding, faceBitmap);

            // Update UI
            captureCount++;
            tvCount.setText("Captured: " + captureCount + " / 10");

            Toast.makeText(this, "Face #" + captureCount + " saved", Toast.LENGTH_SHORT).show();

            // Check if done
            if (captureCount >= 10) {
                btnCaptureFace.setEnabled(false);
                btnCaptureFace.setText("Completed!");
                Toast.makeText(this, "✅ 10 faces saved successfully!", Toast.LENGTH_LONG).show();
            }

        } catch (Exception e) {
            Log.e(TAG, "Error processing face: " + e.getMessage(), e);
            Toast.makeText(this, "Error: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    private void saveEmbedding(float[] embedding, Bitmap faceBitmap) {
        String personName = etPersonName.getText().toString().trim();
        if (personName.isEmpty()) {
            return;
        }

        File dir = new File(getExternalFilesDir(null), "faces/" + personName);

        if (!dir.exists() && !dir.mkdirs()) {
            Toast.makeText(this, "Failed to create directory", Toast.LENGTH_SHORT).show();
            return;
        }

        // Save embedding file
        File embeddingFile = new File(dir, "embedding_" + captureCount + ".txt");

        try (FileOutputStream fos = new FileOutputStream(embeddingFile)) {
            StringBuilder sb = new StringBuilder();
            sb.append("# Person: ").append(personName).append("\n");
            sb.append("# Sample: ").append(captureCount).append("\n");
            sb.append("# Date: ").append(new Date()).append("\n");
            sb.append("# Size: ").append(embedding.length).append("\n");

            for (float value : embedding) {
                sb.append(String.format("%.8f", value)).append("\n");
            }

            fos.write(sb.toString().getBytes());
            Log.d(TAG, "Saved embedding to: " + embeddingFile.getAbsolutePath());

            // Save preview image
            savePreviewImage(faceBitmap, dir, captureCount);

        } catch (Exception e) {
            Log.e(TAG, "Failed to save embedding: " + e.getMessage());
            Toast.makeText(this, "Failed to save embedding", Toast.LENGTH_SHORT).show();
        }
    }

    private void savePreviewImage(Bitmap faceBitmap, File dir, int index) {
        try {
            File imageFile = new File(dir, "preview_" + index + ".jpg");
            FileOutputStream fos = new FileOutputStream(imageFile);
            faceBitmap.compress(Bitmap.CompressFormat.JPEG, 90, fos);
            fos.close();
        } catch (Exception e) {
            Log.e(TAG, "Failed to save preview image: " + e.getMessage());
        }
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