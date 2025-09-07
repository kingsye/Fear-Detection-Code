//Imports and Package Declaration

package com.example.feardetection;

import androidx.appcompat.app.AppCompatActivity;

import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ColorMatrix;
import android.graphics.ColorMatrixColorFilter;
import android.graphics.Paint;
import android.graphics.Rect;
import android.media.Image;
import android.os.Bundle;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import androidx.camera.view.PreviewView;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import com.google.mlkit.vision.common.InputImage;
import android.annotation.SuppressLint;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageFormat;
import android.graphics.YuvImage;
import android.util.Log;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;
import androidx.camera.core.ImageProxy;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.flex.FlexDelegate;
import java.io.ByteArrayOutputStream;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import android.Manifest;
import android.content.pm.PackageManager;

//Class declaration and fields
public class MainActivity extends AppCompatActivity {
    private PreviewView previewView;
    private FaceBoxView faceBoxView;
    private ExecutorService cameraExecutor;
    private Interpreter tflite;
    private FaceDetector faceDetector;
    private boolean useFrontCamera = false;
    private static final int REQUEST_CAMERA_PERMISSION = 200;
    private static final int INPUT_SIZE = 48;
    private static final int OUTPUT_SIZE = 8;
    private static final String[] EXPRESSIONS = {"Anger", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral", "Contempt"};
    private static final int TOAST_DURATION = 3000;
    private int frameCounter = 0;
    private float[][] lastProbabilities = new float[10][OUTPUT_SIZE];
    private int probIndex = 0;

    //onCreate Method

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        faceBoxView = findViewById(R.id.faceBoxView);
        cameraExecutor = Executors.newSingleThreadExecutor();

        Button startCameraButton = findViewById(R.id.startCameraButton);
        Button switchCameraButton = findViewById(R.id.switchCameraButton);

        startCameraButton.setOnClickListener(v -> {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                ActivityCompat.requestPermissions(this, new String[]{Manifest.permission.CAMERA}, REQUEST_CAMERA_PERMISSION);
            } else {
                startCamera();
            }
        });

        switchCameraButton.setOnClickListener(v -> {
            useFrontCamera = !useFrontCamera;
            try {
                stopCamera();
            } catch (ExecutionException | InterruptedException e) {
                throw new RuntimeException(e);
            }
            startCamera();
        });

        try {
            Interpreter.Options options = new Interpreter.Options();
            FlexDelegate delegate = new FlexDelegate();
            options.addDelegate(delegate);
            tflite = new Interpreter(loadModelFile(), options);
            Log.d("ModelLoading", "TensorFlow Lite model loaded successfully with Flex delegate");
            // Initialize probability buffer
            for (int i = 0; i < 10; i++) {
                Arrays.fill(lastProbabilities[i], 0.125f); // 1/8 uniform distribution
            }
        } catch (IOException e) {
            Log.e("ModelLoading", "Failed to load TensorFlow Lite model", e);
            e.printStackTrace();
        }

        FaceDetectorOptions options =
                new FaceDetectorOptions.Builder()
                        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                        .build();
        faceDetector = FaceDetection.getClient(options);
    }
//startCamera Method

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> cameraProviderFuture = ProcessCameraProvider.getInstance(this);

        cameraProviderFuture.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = cameraProviderFuture.get();
                Log.d("CameraProvider", "Camera provider initialized");

                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());

                ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build();

                imageAnalysis.setAnalyzer(ContextCompat.getMainExecutor(this), this::processImageProxy);

                CameraSelector cameraSelector = useFrontCamera ? CameraSelector.DEFAULT_FRONT_CAMERA : CameraSelector.DEFAULT_BACK_CAMERA;

                cameraProvider.unbindAll();
                cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis);
                Log.d("CameraBinding", "Camera bound to lifecycle");

            } catch (ExecutionException | InterruptedException e) {
                Log.e("CameraError", "Failed to initialize camera", e);
                Toast.makeText(this, "Failed to initialize camera: " + e.getMessage(), Toast.LENGTH_SHORT).show();
            }
        }, ContextCompat.getMainExecutor(this));
    }

    //stopCamera Method

    private void stopCamera() throws ExecutionException, InterruptedException {
        ProcessCameraProvider cameraProvider = ProcessCameraProvider.getInstance(this).get();
        cameraProvider.unbindAll();
    }
//loadModelFile Method

    private MappedByteBuffer loadModelFile() throws IOException {
        AssetFileDescriptor fileDescriptor = getAssets().openFd("AffectNet_fear_detection.tflite");
        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }

    // processImageProxy Method

    private void processImageProxy(ImageProxy imageProxy) {
        @SuppressLint("UnsafeOptInUsageError")
        Image mediaImage = imageProxy.getImage();
        if (mediaImage != null) {
            InputImage image = InputImage.fromMediaImage(mediaImage, imageProxy.getImageInfo().getRotationDegrees());
            faceDetector.process(image)
                    .addOnSuccessListener(faces -> {
                        Log.d("FaceDetection", "Detected " + faces.size() + " faces");
                        if (!faces.isEmpty()) {
                            Face face = faces.get(0);
                            Rect boundingBox = face.getBoundingBox();
                            Rect screenBoundingBox = mapBoundingBoxToView(boundingBox, imageProxy.getWidth(), imageProxy.getHeight());
                            runOnUiThread(() -> faceBoxView.setFaceBoundingBox(screenBoundingBox));
                        } else {
                            runOnUiThread(() -> faceBoxView.setFaceBoundingBox(null));
                        }
                        for (Face face : faces) {
                            detectEmotion(face, imageProxy);
                        }
                        // Note: imageProxy is closed in detectEmotion
                    })
                    .addOnFailureListener(e -> {
                        Log.e("FaceDetection", "Face detection failed", e);
                        imageProxy.close(); // Already present, just confirming
                    });
        } else {
            imageProxy.close();
        }
    }

    // mapBoundingBoxToView Method

    private Rect mapBoundingBoxToView(Rect boundingBox, int imageWidth, int imageHeight) {
        int viewWidth = faceBoxView.getWidth();
        int viewHeight = faceBoxView.getHeight();

        float scaleX = (float) viewWidth / imageHeight;
        float scaleY = (float) viewHeight / imageWidth;

        int left = (int) (boundingBox.left * scaleX);
        int top = (int) (boundingBox.top * scaleY);
        int right = (int) (boundingBox.right * scaleX);
        int bottom = (int) (boundingBox.bottom * scaleY);

        float widthIncreaseFactor = 1.1f;
        float heightDecreaseFactor = 1.1f;

        int boxWidth = right - left;
        int boxHeight = bottom - top;

        int newWidth = (int) (boxWidth * widthIncreaseFactor);
        int newHeight = (int) (boxHeight * heightDecreaseFactor);

        int offsetX = (newWidth - boxWidth) / 2;
        int offsetY = (boxHeight - newHeight) / 2;

        left -= offsetX;
        top += offsetY;
        right = left + newWidth;
        bottom = top + newHeight;

        left = Math.max(0, left);
        top = Math.max(0, top);
        right = Math.min(viewWidth, right);
        bottom = Math.min(viewHeight, bottom);

        if (useFrontCamera) {
            int mirroredLeft = viewWidth - right;
            int mirroredRight = viewWidth - left;
            return new Rect(mirroredLeft, top, mirroredRight, bottom);
        }

        return new Rect(left, top, right, bottom);
    }

    //detectEmotion Method

    private void detectEmotion(Face face, ImageProxy imageProxy) {
        new Thread(() -> {
            try {
                if (tflite == null) {
                    Log.e("EmotionDetection", "TensorFlow Lite Interpreter is null");
                    return;
                }

                Bitmap faceBitmap = imageToBitmap(imageProxy);
                if (faceBitmap == null) {
                    Log.e("EmotionDetection", "Failed to convert image to bitmap");
                    return;
                }

                Rect faceBoundingBox = face.getBoundingBox();
                int left = Math.max(0, faceBoundingBox.left);
                int top = Math.max(0, faceBoundingBox.top);
                int right = Math.min(faceBitmap.getWidth(), faceBoundingBox.right);
                int bottom = Math.min(faceBitmap.getHeight(), faceBoundingBox.bottom);

                int width = right - left;
                int height = bottom - top;

                if (width <= 0 || height <= 0) {
                    Log.e("EmotionDetection", "Invalid face bounding box size");
                    return;
                }

                Log.d("EmotionDetection", "Frame " + frameCounter + " Face Box: [" + left + ", " + top + ", " + width + ", " + height + "]");

                Bitmap croppedFaceBitmap = Bitmap.createBitmap(faceBitmap, left, top, width, height);
                Bitmap resizedFaceBitmap = Bitmap.createScaledBitmap(croppedFaceBitmap, INPUT_SIZE, INPUT_SIZE, false);

                ByteBuffer inputBuffer = preprocessImage(resizedFaceBitmap);

                float[][] emotionProbabilities = new float[1][8];
                tflite.run(inputBuffer, emotionProbabilities);

                float[] probabilities = softmax(emotionProbabilities[0]);
                lastProbabilities[probIndex % 10] = probabilities;
                probIndex++;
                float[] smoothedProbs = smoothProbabilities();

                frameCounter++;
                if (frameCounter % 10 == 0) {
                    Log.d("EmotionDetection", "Frame " + frameCounter + " Raw logits: " + Arrays.toString(emotionProbabilities[0]));
                    Log.d("EmotionDetection", "Frame " + frameCounter + " Probabilities: " + Arrays.toString(probabilities));
                    Log.d("EmotionDetection", "Frame " + frameCounter + " Smoothed Probabilities: " + Arrays.toString(smoothedProbs));
                }

                StringBuilder resultBuilder = new StringBuilder("Emotion Probabilities:\n");
                for (int i = 0; i < OUTPUT_SIZE; i++) {
                    resultBuilder.append(EXPRESSIONS[i])
                            .append(": ")
                            .append(String.format("%.2f", smoothedProbs[i] * 100))
                            .append("%\n");
                }

                int predictedEmotionIndex = 0;
                float maxProbability = smoothedProbs[0];
                for (int i = 1; i < OUTPUT_SIZE; i++) {
                    if (smoothedProbs[i] > maxProbability) {
                        maxProbability = smoothedProbs[i];
                        predictedEmotionIndex = i;
                    }
                }

                String predictedEmotion = EXPRESSIONS[predictedEmotionIndex];
                resultBuilder.append("\nMost likely emotion: ")
                        .append(predictedEmotion)
                        .append(" (Confidence: ")
                        .append(String.format("%.2f", maxProbability * 100))
                        .append("%)");

                final String result = resultBuilder.toString();

                runOnUiThread(() -> {
                    TextView emotionResultTextView = findViewById(R.id.emotionResultTextView);
                    emotionResultTextView.setText(result);
                    // Set text color to red if predicted emotion is Fear, else white
                    if (predictedEmotion.equals("Fear")) {
                        emotionResultTextView.setTextColor(Color.RED);
                    } else {
                        emotionResultTextView.setTextColor(Color.GREEN);
                    }
                    Rect mappedBoundingBox = mapBoundingBoxToView(faceBoundingBox, faceBitmap.getWidth(), faceBitmap.getHeight());
                    faceBoxView.setFaceBoundingBox(mappedBoundingBox);
                });

            } catch (Exception e) {
                Log.e("EmotionDetection", "Error detecting emotion", e);
            } finally {
                imageProxy.close();
            }
        }).start();
    }

    //imageToBitmap Method

    private Bitmap imageToBitmap(ImageProxy imageProxy) {
        try {
            @SuppressLint("UnsafeOptInUsageError")
            Image image = imageProxy.getImage();

            if (image == null) {
                Log.e("ImageConversion", "ImageProxy has no Image");
                return null;
            }

            Image.Plane[] planes = image.getPlanes();
            ByteBuffer yBuffer = planes[0].getBuffer();
            ByteBuffer uBuffer = planes[1].getBuffer();
            ByteBuffer vBuffer = planes[2].getBuffer();

            int ySize = yBuffer.remaining();
            int uSize = uBuffer.remaining();
            int vSize = vBuffer.remaining();

            byte[] nv21 = new byte[ySize + uSize + vSize];
            yBuffer.get(nv21, 0, ySize);
            vBuffer.get(nv21, ySize, vSize);
            uBuffer.get(nv21, ySize + vSize, uSize);

            int width = image.getWidth();
            int height = image.getHeight();
            YuvImage yuvImage = new YuvImage(nv21, ImageFormat.NV21, width, height, null);

            ByteArrayOutputStream out = new ByteArrayOutputStream();
            yuvImage.compressToJpeg(new Rect(0, 0, width, height), 100, out);
            byte[] imageBytes = out.toByteArray();
            return BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.length);
        } catch (Exception e) {
            Log.e("ImageConversion", "Error converting ImageProxy to Bitmap", e);
            return null;
        }
    }

    // preprocessImage Method

    private ByteBuffer preprocessImage(Bitmap originalBitmap) {
        // Resize to 48x48
        Bitmap resizedBitmap = Bitmap.createScaledBitmap(originalBitmap, 48, 48, true);

        // Convert to grayscale
        Bitmap grayscaleBitmap = Bitmap.createBitmap(48, 48, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(grayscaleBitmap);
        Paint paint = new Paint();
        ColorMatrix cm = new ColorMatrix();
        cm.setSaturation(0);
        paint.setColorFilter(new ColorMatrixColorFilter(cm));
        canvas.drawBitmap(resizedBitmap, 0, 0, paint);

        // Allocate buffer for 1x48x48x1 float values (9216 bytes)
        ByteBuffer buffer = ByteBuffer.allocateDirect(1 * 48 * 48 * 1 * 4).order(ByteOrder.nativeOrder());

        // Fill buffer with grayscale values
        for (int y = 0; y < 48; y++) {
            for (int x = 0; x < 48; x++) {
                int pixel = grayscaleBitmap.getPixel(x, y);
                float value = ((pixel >> 16) & 0xFF) / 255.0f; // Normalize red channel (grayscale) to [0, 1]
                buffer.putFloat(value);
            }
        }

        buffer.rewind();
        return buffer;
    }

    //softmax Method

    private float[] softmax(float[] logits) {
        float maxLogit = logits[0];
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > maxLogit) {
                maxLogit = logits[i];
            }
        }

        float sum = 0.0f;
        float[] probs = new float[logits.length];
        for (int i = 0; i < logits.length; i++) {
            probs[i] = (float) Math.exp(logits[i] - maxLogit);
            sum += probs[i];
        }
        for (int i = 0; i < probs.length; i++) {
            probs[i] /= sum;
        }
        return probs;
    }

    // smoothProbabilities Method

    private float[] smoothProbabilities() {
        float[] smoothed = new float[OUTPUT_SIZE];
        int validFrames = Math.min(probIndex, 10);
        if (validFrames == 0) {
            Arrays.fill(smoothed, 0.125f); // 1/8 uniform distribution
            return smoothed;
        }
        for (int i = 0; i < OUTPUT_SIZE; i++) {
            float sum = 0;
            for (int j = 0; j < validFrames; j++) {
                sum += lastProbabilities[j][i];
            }
            smoothed[i] = sum / validFrames;
        }
        return smoothed;
    }
}