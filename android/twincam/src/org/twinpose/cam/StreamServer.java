package org.twinpose.cam;

import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.SystemClock;
import android.util.Log;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.Set;

/**
 * The first JSON line of a TCP connection selects its role:
 * - no role: camera settings. The PC receives a JSON line and binary frame packets; further lines are commands.
 *   A new stream replaces the old one.
 * - "control": every line is a command answered with the phone's status, also while another program streams.
 * - "clock": clock-sync pings as on UDP, for connections that cannot carry UDP (USB).
 * UDP on the same port answers clock-sync pings.
 */
final class StreamServer {
    static final String TAG = "TwinCam";
    static final int PROTOCOL = 2;
    private static final int PING_MAGIC = 0x47505054; // "TPPG"

    interface StatusListener {
        void onStatus(String status);
    }

    private final Context context;
    private final int port;
    private final StatusListener listener;
    private volatile boolean closed;
    private ServerSocket serverSocket;
    private DatagramSocket pingSocket;
    private final Object streamLock = new Object(); // one camera session at a time
    private final Set<Socket> sockets = new HashSet<>();
    private volatile Socket streamSocket;
    private volatile CameraSession activeSession;

    StreamServer(Context context, int port, StatusListener listener) {
        this.context = context;
        this.port = port;
        this.listener = listener;
    }

    void start() {
        new Thread(this::acceptLoop, "twincam-accept").start();
        Thread ping = new Thread(this::pingLoop, "twincam-ping");
        ping.setPriority(Thread.MAX_PRIORITY);
        ping.start();
    }

    synchronized void close() {
        closed = true;
        closeQuietly(serverSocket);
        for (Socket s : new ArrayList<>(sockets)) {
            closeQuietly(s);
        }
        if (pingSocket != null) {
            pingSocket.close();
        }
    }

    private void acceptLoop() {
        try {
            ServerSocket ss = new ServerSocket(port);
            synchronized (this) {
                serverSocket = ss;
                if (closed) {
                    closeQuietly(ss);
                    return;
                }
            }
            while (!closed) {
                Socket s = ss.accept();
                new Thread(() -> serve(s), "twincam-client").start();
            }
        } catch (IOException e) {
            if (!closed) {
                Log.e(TAG, "accept failed", e);
                listener.onStatus("server error: " + e.getMessage());
            }
        }
    }

    private void serve(Socket s) {
        synchronized (this) {
            if (closed) {
                closeQuietly(s);
                return;
            }
            sockets.add(s);
        }
        try {
            s.setTcpNoDelay(true);
            InputStream in = s.getInputStream();
            String first = readLine(in);
            if (first == null) {
                return;
            }
            JSONObject request = new JSONObject(first);
            switch (request.optString("role", "stream")) {
                case "control":
                    control(s, in, request);
                    break;
                case "clock":
                    answerPings(s, in);
                    break;
                default:
                    stream(s, in, request);
            }
        } catch (Exception e) {
            if (!closed && !s.isClosed()) {
                Log.w(TAG, "client ended", e);
                sendError(s, e);
            }
        } finally {
            closeQuietly(s);
            synchronized (this) {
                sockets.remove(s);
            }
        }
    }

    private void stream(Socket s, InputStream in, JSONObject settings) throws Exception {
        synchronized (this) {
            closeQuietly(streamSocket); // a new stream replaces the old one
            streamSocket = s;
        }
        String end = "waiting for the PC";
        synchronized (streamLock) { // the camera must be released before it can be reopened
            CameraSession session = null;
            try {
                s.setSendBufferSize(128 * 1024);
                session = new CameraSession(context, s.getOutputStream(), settings, () -> closeQuietly(s));
                session.start();
                activeSession = session;
                listener.onStatus("streaming to " + peer(s));
                String line;
                while ((line = readLine(in)) != null) {
                    session.command(new JSONObject(line));
                }
            } catch (Exception e) {
                if (!s.isClosed()) {
                    end = "last error: " + e.getMessage();
                    throw e;
                }
            } finally {
                activeSession = null;
                if (session != null) {
                    session.close();
                }
                synchronized (this) {
                    if (streamSocket == s) {
                        streamSocket = null;
                    }
                }
                if (!closed) {
                    listener.onStatus(end);
                }
            }
        }
    }

    private void control(Socket s, InputStream in, JSONObject request) throws Exception {
        String line;
        do {
            CameraSession session = activeSession;
            if (session != null && request.has("cmd")) {
                session.command(request);
            }
            s.getOutputStream().write((status(session, request) + "\n").getBytes(StandardCharsets.UTF_8));
            line = readLine(in);
            if (line != null) {
                request = new JSONObject(line);
            }
        } while (line != null);
    }

    private JSONObject status(CameraSession session, JSONObject request) throws Exception {
        JSONObject o = new JSONObject()
                .put("role", "control")
                .put("protocol", PROTOCOL)
                .put("model", Build.MODEL)
                .put("streaming", streamSocket != null); // also while a new stream waits for the camera
        if (request.optInt("describe") != 0) {
            o.put("capabilities", CameraInfo.describe(context, request.optString("camera_id", "0")));
        }
        if (session != null) {
            Socket current = streamSocket;
            o.put("client", current == null ? "" : peer(current)).put("settings", session.currentSettings());
        }
        Intent battery = context.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (battery != null) {
            o.put("battery", battery.getIntExtra(BatteryManager.EXTRA_LEVEL, -1));
            o.put("temperature", battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0);
        }
        return o;
    }

    private static String peer(Socket s) {
        InetAddress a = s.getInetAddress();
        return a == null || a.isLoopbackAddress() ? "USB" : a.getHostAddress();
    }

    private static void answerPings(Socket s, InputStream in) throws IOException {
        DataInputStream data = new DataInputStream(in);
        byte[] buf = new byte[24];
        while (true) {
            try {
                data.readFully(buf, 0, 16);
            } catch (EOFException e) {
                return;
            }
            ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN).putLong(16, System.nanoTime());
            s.getOutputStream().write(buf);
        }
    }

    /** Reads byte by byte so that nothing after the line is swallowed; lines are short and rare. */
    private static String readLine(InputStream in) throws IOException {
        ByteArrayOutputStream line = new ByteArrayOutputStream();
        int c;
        while ((c = in.read()) != '\n') {
            if (c < 0) {
                return null;
            }
            if (line.size() > 64 * 1024) {
                throw new IOException("line is too long");
            }
            line.write(c);
        }
        return line.toString("UTF-8");
    }

    private static void sendError(Socket s, Exception e) {
        try {
            String msg = new JSONObject().put("error", String.valueOf(e.getMessage())) + "\n";
            s.getOutputStream().write(msg.getBytes(StandardCharsets.UTF_8));
        } catch (Exception ignored) {
            // The PC is gone, nobody to tell.
        }
    }

    private void pingLoop() {
        while (!closed) {
            try {
                answerDatagrams();
            } catch (IOException e) {
                // For example Wi-Fi that dropped for a moment. The video reconnects, so the clock has to come back too.
                if (!closed) {
                    Log.w(TAG, "ping failed", e);
                    SystemClock.sleep(200);
                }
            }
        }
    }

    private void answerDatagrams() throws IOException {
        byte[] buf = new byte[32];
        try (DatagramSocket ds = new DatagramSocket(port)) {
            synchronized (this) {
                pingSocket = ds;
                if (closed) {
                    return;
                }
            }
            while (true) {
                DatagramPacket p = new DatagramPacket(buf, buf.length);
                ds.receive(p);
                long now = System.nanoTime();
                ByteBuffer b = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN);
                if (p.getLength() != 16 || b.getInt(0) != PING_MAGIC) {
                    continue;
                }
                b.putLong(16, now);
                p.setLength(24);
                ds.send(p);
            }
        }
    }

    static void closeQuietly(java.io.Closeable c) {
        if (c != null) {
            try {
                c.close();
            } catch (IOException ignored) {
                // Already closed.
            }
        }
    }
}
