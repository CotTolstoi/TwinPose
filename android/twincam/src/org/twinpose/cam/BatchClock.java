package org.twinpose.cam;

/**
 * Capture times for an encoder that replaces them with made-up ones.
 *
 * The camera reports one true time per batch and the encoder keeps the order, so frame n belongs to batch n / size,
 * counted from the first key frame: the encoder sends one extra packet before it.
 * Two signs show that frames got lost and move the numbering. The frames of a batch are encoded together, so batches
 * that begin in the middle of a counted one mean lost frames. A lost batch makes every later frame look one batch too
 * old, which lengthens the delay between a batch being reported and being encoded. A slower encoder does that too, so
 * the change has to last and the normal delay follows small changes. A batch lost in the first second goes unnoticed.
 */
final class BatchClock {
    private static final int RING = 256;
    private static final int SHIFTED_STARTS = 8;
    private static final int START_DELAYS = 30;
    private static final int SHIFTED_DELAYS = 60;

    private final int batch;
    private final long framePeriodNs;
    private final long[] captured = new long[RING];
    private final long[] reported = new long[RING];
    private int batches;
    private int frames;
    private int skippedBatches;
    private long lastEncoded;
    private int lastStart;
    private int shiftedStarts;
    private int startDelays;
    private long normalDelay;
    private long delaySum;
    private int shiftedDelays;

    BatchClock(int batch, long framePeriodNs) {
        this.batch = batch;
        this.framePeriodNs = framePeriodNs;
    }

    synchronized void onBatch(long sensorTimestampNs, long nowNs) {
        captured[batches % RING] = sensorTimestampNs;
        reported[batches % RING] = nowNs;
        batches++;
    }

    /** Capture time of the next encoded frame, or 0 before the first key frame or the first reported batch. */
    synchronized long next(long nowNs, boolean key) {
        if (frames == 0 && !key) {
            return 0;
        }
        checkStart(nowNs);
        int index = frames / batch + skippedBatches;
        int within = frames % batch;
        frames++;
        if (batches == 0) {
            return 0;
        }
        int known = Math.max(Math.min(index, batches - 1), batches - RING + 1);
        long batchPeriod = framePeriodNs * batch;
        long time = captured[Math.max(0, known) % RING] + (index - known) * batchPeriod + within * framePeriodNs;
        if (within == 0) {
            checkDelay(nowNs - reported[Math.max(0, known) % RING] - (index - known) * batchPeriod, batchPeriod);
        }
        return time;
    }

    /** A longer pause means that a new batch begins with this frame. */
    private void checkStart(long nowNs) {
        boolean start = nowNs - lastEncoded > framePeriodNs * 3 / 2;
        lastEncoded = nowNs;
        if (!start) {
            return;
        }
        int within = frames % batch;
        shiftedStarts = within != 0 && frames - lastStart == batch ? shiftedStarts + 1 : 0;
        if (shiftedStarts == SHIFTED_STARTS) {
            frames += batch - within;
            shiftedStarts = 0;
        }
        lastStart = frames;
    }

    private void checkDelay(long delay, long batchPeriod) {
        if (startDelays < START_DELAYS) { // the delay changes a lot while camera and encoder start
            startDelays++;
            normalDelay += (delay - normalDelay) / 4;
            return;
        }
        if (Math.abs(delay - normalDelay) < batchPeriod * 7 / 10) {
            if (shiftedDelays > 0) { // jitter must not restart the count or drag the normal delay along
                delaySum -= delaySum / shiftedDelays--;
            } else {
                normalDelay += (delay - normalDelay) / 16;
            }
            return;
        }
        delaySum += delay - normalDelay;
        if (++shiftedDelays == SHIFTED_DELAYS) {
            skippedBatches += (int) Math.round(delaySum / (double) SHIFTED_DELAYS / batchPeriod);
            delaySum = 0;
            shiftedDelays = 0;
        }
    }
}
