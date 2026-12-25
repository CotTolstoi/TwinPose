package org.twinpose.cam;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Random;
import java.util.function.IntPredicate;
import java.util.function.IntToDoubleFunction;

/** Runs on the PC as a part of build.ps1. The timing is the one measured on a Redmi Note 8 2021 at 60 FPS. */
final class BatchClockTest {
    private static final int BATCH = 4;
    private static final int FPS = 120;
    private static final int SECONDS = 20;
    private static final long PERIOD_NS = 1_000_000_000L / FPS;
    private static final long REPORT_NS = 56_000_000L;

    private static final class Event {
        final long time;
        final long captured;
        final boolean report;
        final boolean extra;

        Event(long time, long captured, boolean report, boolean extra) {
            this.time = time;
            this.captured = captured;
            this.report = report;
            this.extra = extra;
        }
    }

    private BatchClockTest() {
    }

    /** Largest error in ms for each second. delayMs: from the report of a batch to its first encoded frame, by batch. */
    private static double[] errors(IntToDoubleFunction delayMs, IntPredicate lost) {
        Random random = new Random(1);
        List<Event> events = new ArrayList<>();
        long last = 0;
        for (int n = 0; n < FPS * SECONDS; n++) {
            int batch = n / BATCH;
            long start = 1_000_000_000L + batch * BATCH * PERIOD_NS;
            long captured = start + n % BATCH * PERIOD_NS;
            if (n % BATCH == 0) {
                events.add(new Event(start + REPORT_NS, captured, true, false));
            }
            if (lost.test(n)) {
                continue;
            }
            double jitter = n % BATCH == 0 ? 3.0 * random.nextDouble() : 0.0;
            last = Math.max(last + 400_000L, start + REPORT_NS + (long) ((delayMs.applyAsDouble(batch) + jitter) * 1e6));
            if (n == 0) {
                events.add(new Event(last - 20_000_000L, captured, false, true));
            }
            events.add(new Event(last, captured, false, false));
        }
        events.sort(Comparator.comparingLong(e -> e.time));

        BatchClock clock = new BatchClock(BATCH, PERIOD_NS);
        double[] worst = new double[SECONDS];
        boolean key = true;
        for (Event e : events) {
            if (e.report) {
                clock.onBatch(e.captured, e.time);
                continue;
            }
            long time = clock.next(e.time, !e.extra && key);
            if (e.extra) {
                check(time == 0, "the packet before the first key frame has no time");
                continue;
            }
            key = false;
            int second = (int) ((e.captured - 1_000_000_000L) / 1_000_000_000L);
            worst[second] = Math.max(worst[second], Math.abs(time - e.captured) / 1e6);
        }
        return worst;
    }

    private static void check(boolean ok, String what) {
        if (!ok) {
            throw new AssertionError(what);
        }
    }

    /** Errors are allowed only from second "from" up to, but not including, second "to". */
    private static void checkRight(String name, double[] errors, int from, int to) {
        for (int s = 0; s < errors.length; s++) {
            check(s >= from && s < to || errors[s] < 0.01, name + ": " + errors[s] + " ms wrong in second " + s);
        }
    }

    public static void main(String[] args) {
        IntPredicate none = n -> false;
        // The delay on the phone grows from 29 to 42 ms in the first second.
        checkRight("normal", errors(b -> b < 20 ? 29 : 41, none), 0, 0);
        checkRight("one early report", errors(b -> b == 10 ? 5 : 41, none), 0, 0);
        checkRight("encoder starts slowly", errors(b -> Math.max(41, 200 - b * 33), none), 0, 0);
        checkRight("slowly growing delay", errors(b -> 30 + b * 0.1, none), 0, 0);
        checkRight("slow for 1.5 s", errors(b -> b >= 180 && b < 225 ? 71 : 41, none), 0, 0);
        for (int normal : new int[] {24, 41}) {
            IntToDoubleFunction delay = b -> normal;
            checkRight("lost batch", errors(delay, n -> n / BATCH == 150), 5, 8);
            for (int count = 1; count < BATCH; count++) {
                int end = 601 + count;
                checkRight(count + " lost frames", errors(delay, n -> n > 600 && n < end), 5, count == 1 ? 6 : 8);
            }
            for (int seed = 0; seed < 20; seed++) {
                Random random = new Random(seed);
                double[] jitter = random.doubles(FPS * SECONDS / BATCH).map(x -> 5 * random.nextGaussian()).toArray();
                checkRight("lost batch, uneven delay", errors(b -> normal + jitter[b], n -> n / BATCH == 150), 5, 9);
            }
            checkRight("slow for 6 s", errors(b -> normal + (b >= 180 && b < 360 ? 30 : 0), none), 6, 15);
        }
        System.out.println("BatchClock test passed");
    }
}
