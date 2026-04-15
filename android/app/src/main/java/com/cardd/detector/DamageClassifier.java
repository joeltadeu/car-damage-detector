package com.cardd.detector;

import android.content.Context;
import android.graphics.Bitmap;
import org.tensorflow.lite.Interpreter;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.LinkedHashMap;
import java.util.Map;

public class DamageClassifier {

    private static final String MODEL_FILE = "cardd_model_v3.tflite";
    private static final String[] CLASSES = {
            "Crack", "Dent", "Glass Shatter", "Lamp Broken", "Scratch", "Tire Flat"
    };

    private final Interpreter interpreter;

    public DamageClassifier(Context context) throws IOException {
        MappedByteBuffer model = loadModelFile(context);
        Interpreter.Options options = new Interpreter.Options();
        options.setNumThreads(2);
        this.interpreter = new Interpreter(model, options);
    }

    private MappedByteBuffer loadModelFile(Context context) throws IOException {
        android.content.res.AssetFileDescriptor fd =
                context.getAssets().openFd(MODEL_FILE);
        FileInputStream fis = new FileInputStream(fd.getFileDescriptor());
        FileChannel channel = fis.getChannel();
        return channel.map(
                FileChannel.MapMode.READ_ONLY,
                fd.getStartOffset(),
                fd.getDeclaredLength()
        );
    }

    public Result classify(Bitmap bitmap) {
        Bitmap resized = Bitmap.createScaledBitmap(bitmap, 224, 224, true);

        float[][][][] input = new float[1][224][224][3];
        int[] pixels = new int[224 * 224];
        resized.getPixels(pixels, 0, 224, 0, 0, 224, 224);

        for (int y = 0; y < 224; y++) {
            for (int x = 0; x < 224; x++) {
                int px = pixels[y * 224 + x];
                input[0][y][x][0] = ((px >> 16) & 0xFF) / 255.0f;
                input[0][y][x][1] = ((px >> 8)  & 0xFF) / 255.0f;
                input[0][y][x][2] = ( px        & 0xFF) / 255.0f;
            }
        }

        float[][] output = new float[1][CLASSES.length];
        interpreter.run(input, output);

        int bestIdx = 0;
        for (int i = 1; i < CLASSES.length; i++) {
            if (output[0][i] > output[0][bestIdx]) bestIdx = i;
        }

        Map<String, Float> scores = new LinkedHashMap<>();
        for (int i = 0; i < CLASSES.length; i++) {
            scores.put(CLASSES[i], output[0][i]);
        }

        return new Result(CLASSES[bestIdx], output[0][bestIdx], scores);
    }

    public static class Result {
        public final String label;
        public final float confidence;
        public final Map<String, Float> scores;

        Result(String label, float confidence, Map<String, Float> scores) {
            this.label = label;
            this.confidence = confidence;
            this.scores = scores;
        }
    }

    public void close() {
        interpreter.close();
    }
}