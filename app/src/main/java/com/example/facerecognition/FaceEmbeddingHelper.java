package com.example.facerecognition;

import android.content.Context;
import android.graphics.Bitmap;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.support.common.FileUtil;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

public class FaceEmbeddingHelper {

    private static final int INPUT_SIZE = 112;
    private static final int EMBEDDING_SIZE = 192;

    private Interpreter interpreter;

    public FaceEmbeddingHelper(Context context) throws IOException {
        Interpreter.Options options = new Interpreter.Options();
        options.setNumThreads(4);

        interpreter = new Interpreter(
                FileUtil.loadMappedFile(context, "mobilefacenet.tflite"),
                options
        );
    }

    public float[] getEmbedding(Bitmap bitmap) {

        Bitmap resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true);

        ByteBuffer inputBuffer =
                ByteBuffer.allocateDirect(1 * INPUT_SIZE * INPUT_SIZE * 3 * 4);
        inputBuffer.order(ByteOrder.nativeOrder());

        int[] pixels = new int[INPUT_SIZE * INPUT_SIZE];
        resized.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);

        for (int pixel : pixels) {
            float r = ((pixel >> 16) & 0xFF) / 255.0f;
            float g = ((pixel >> 8) & 0xFF) / 255.0f;
            float b = (pixel & 0xFF) / 255.0f;

            // MobileFaceNet normalization
            inputBuffer.putFloat((r - 0.5f) * 2);
            inputBuffer.putFloat((g - 0.5f) * 2);
            inputBuffer.putFloat((b - 0.5f) * 2);
        }

        float[][] output = new float[1][EMBEDDING_SIZE];
        interpreter.run(inputBuffer, output);

        l2Normalize(output[0]);
        return output[0];
    }

    private void l2Normalize(float[] vector) {
        float sum = 0f;
        for (float v : vector) sum += v * v;
        float norm = (float) Math.sqrt(sum);

        for (int i = 0; i < vector.length; i++) {
            vector[i] /= norm;
        }
    }

    public void close() {
        if (interpreter != null) {
            interpreter.close();
            interpreter = null;
        }
    }
}
