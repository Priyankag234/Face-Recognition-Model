package com.example.facerecognition;

import android.content.Intent;
import android.os.Bundle;
import android.widget.Button;

import androidx.appcompat.app.AppCompatActivity;

public class MainActivity extends AppCompatActivity {

    Button btnAddFace, btnVerifyFace;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        btnAddFace = findViewById(R.id.btnAddFace);
        btnVerifyFace = findViewById(R.id.btnVerifyFace);

        btnAddFace.setOnClickListener(v -> {
            Intent intent = new Intent(MainActivity.this, AddFaceActivity.class);
            startActivity(intent);
        });
        btnVerifyFace.setOnClickListener(v -> {
            Intent intent = new Intent(MainActivity.this, VerifyFaceActivity.class);
            startActivity(intent);
        });

    }
}
