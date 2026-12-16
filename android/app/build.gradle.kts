plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "kz.qalqan.guard"
    compileSdk = 36
    defaultConfig {
        applicationId = "kz.qalqan.guard"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "0.1"
    }
    buildTypes {
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    // WebSocket к ноутбуку; кроме неё приложение использует только Android SDK
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
}
