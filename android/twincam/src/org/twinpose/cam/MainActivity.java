package org.twinpose.cam;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.WindowManager;
import android.widget.TextView;

import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.util.Collections;

/** Shows the address to type on the PC and keeps the camera server alive while it is on screen. */
public final class MainActivity extends Activity {
    static final int PORT = 8090;

    private TextView text;
    private StreamServer server;
    private WifiManager.WifiLock wifiLock;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true); // the PC can open the app over USB while the phone sleeps
            setTurnScreenOn(true);
        }
        text = new TextView(this);
        text.setBackgroundColor(Color.BLACK);
        text.setTextColor(Color.LTGRAY);
        text.setTextSize(20);
        text.setGravity(Gravity.CENTER);
        setContentView(text);
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startServer();
        } else {
            requestPermissions(new String[] {Manifest.permission.CAMERA}, 1);
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
            startServer();
        } else {
            text.setText("Camera permission is required");
        }
    }

    @Override
    protected void onStop() {
        if (server != null) {
            server.close();
            server = null;
        }
        if (wifiLock != null) {
            wifiLock.release();
            wifiLock = null;
        }
        super.onStop();
    }

    private void startServer() {
        if (server != null) {
            return;
        }
        WifiManager wifi = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
        // Low-latency mode turns off Wi-Fi power save, the usual reason for 50-100 ms ping spikes on phones.
        int mode = Build.VERSION.SDK_INT >= 29
                ? WifiManager.WIFI_MODE_FULL_LOW_LATENCY : WifiManager.WIFI_MODE_FULL_HIGH_PERF;
        wifiLock = wifi.createWifiLock(mode, "TwinCam");
        wifiLock.acquire();
        server = new StreamServer(this, PORT, this::showStatus);
        server.start();
        showStatus("waiting for the PC");
    }

    private void showStatus(String status) {
        runOnUiThread(() -> text.setText("TwinCam\n\ntwincam://" + localAddress() + ":" + PORT + "\nUSB: twincam://usb\n\n" + status));
    }

    private static String localAddress() {
        try {
            for (NetworkInterface nic : Collections.list(NetworkInterface.getNetworkInterfaces())) {
                if (!nic.isUp() || nic.isLoopback() || !nic.getName().startsWith("wlan")) {
                    continue;
                }
                for (InetAddress a : Collections.list(nic.getInetAddresses())) {
                    if (a instanceof Inet4Address) {
                        return a.getHostAddress();
                    }
                }
            }
        } catch (java.net.SocketException ignored) {
            // Falls through to the placeholder below.
        }
        return "<no Wi-Fi>";
    }
}
