package com.example.feardetection;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.util.AttributeSet;
import android.view.View;

public class FaceBoxView extends View {
    private Rect faceBoundingBox;
    private final Paint paint;

    public FaceBoxView(Context context, AttributeSet attrs) {
        super(context, attrs);
        paint = new Paint();
        paint.setColor(Color.RED);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(5f);
    }

    public void setFaceBoundingBox(Rect rect) {
        this.faceBoundingBox = rect;
        invalidate(); // Redraw the view
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (faceBoundingBox != null) {
            canvas.drawRect(faceBoundingBox, paint);
        }
    }
}
