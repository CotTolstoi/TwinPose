package org.twinpose.cam;

import android.content.Context;
import android.util.Log;

import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/**
 * TCP: the PC sends one JSON line with camera settings, then receives a JSON line and binary frame packets.
 * Further JSON lines from the PC are commands. UDP on the same port answers clock-sync pings.
 */
final class StreamServer {
    static final String TAG = "TwinCam";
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
    private Socket client;
    private Thread clientThread;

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
        closeQuietly(client);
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
                Thread previous;
                synchronized (this) {
                    closeQuietly(client); // a new PC connection replaces the old one
                    client = s;
                    previous = clientThread;
                }
                if (previous != null) {
                    previous.join(3000); // the camera must be released before it can be reopened
                }
                Thread t = new Thread(() -> serve(s), "twincam-client");
                synchronized (this) {
                    clientThread = t;
                }
                t.start();
            }
        } catch (IOException | InterruptedException e) {
            if (!closed) {
                Log.e(TAG, "accept failed", e);
                listener.onStatus("server error: " + e.getMessage());
            }
        }
    }

    private void serve(Socket s) {
        CameraSession session = null;
        String end = "waiting for the PC";
        try {
            s.setTcpNoDelay(true);
            s.setSendBufferSize(128 * 1024);
            BufferedReader in = new BufferedReader(new InputStreamReader(s.getInputStream(), StandardCharsets.UTF_8));
            String first = in.readLine();
            if (first == null) {
                return;
            }
            session = new CameraSession(context, s.getOutputStream(), new JSONObject(first), () -> closeQuietly(s));
            session.start();
            listener.onStatus("streaming to " + s.getInetAddress().getHostAddress());
            String line;
            while ((line = in.readLine()) != null) {
                session.command(new JSONObject(line));
            }
        } catch (Exception e) {
            if (!closed && !s.isClosed()) {
                Log.w(TAG, "client ended", e);
                end = "last error: " + e.getMessage();
                sendError(s, e);
            }
        } finally {
            if (session != null) {
                session.close();
            }
            closeQuietly(s);
            if (!closed) {
                listener.onStatus(end);
            }
        }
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
        byte[] buf = new byte[32];
        try {
            DatagramSocket ds = new DatagramSocket(port);
            synchronized (this) {
                pingSocket = ds;
                if (closed) {
                    ds.close();
                    return;
                }
            }
            while (!closed) {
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
        } catch (IOException e) {
            if (!closed) {
                Log.e(TAG, "ping failed", e);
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
