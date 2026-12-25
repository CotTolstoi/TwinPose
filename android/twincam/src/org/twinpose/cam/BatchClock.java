package org.twinpose.cam;

/**
 * Capture times for an encoder that replaces them with made-up ones.
 *
 * The camera reports one true time per batch and the encoder keeps the order, so frame n belongs to batch n / size.
 * If the encoder ever loses a batch, every later frame would look one batch too old; the delay between a batch
 * being reported and being encoded shows that, and the numbering is moved.
 */
final class BatchClock {
    private static final int RING = 256;
    private static final int CHECK_FRAMES = 120;

    private final int batch;
    private final long framePeriodNs;
    private final long[] captured = new long[RING];
    private final long[] reported = new long[RING];
    private int batches;
    private int frames;
    private int skippedBatches;
    private long delaySum;
    private int delayCount;
    private long normalDelay;
    private int checks;

    BatchClock(int batch, long framePeriodNs) {
        this.batch = batch;
        this.framePeriodNs = framePeriodNs;
    }

    synchronized void onBatch(long sensorTimestampNs, long nowNs) {
        captured[batches % RING] = sensorTimestampNs;
        reported[batches % RING] = nowNs;
        batches++;
    }

    /** Capture time of the next encoded frame, or 0 when no batch was reported yet. */
    synchronized long next(long nowNs) {
        int index = frames / batch + skippedBatches;
        int within = frames % batch;
        frames++;
        if (batches == 0) {
            return 0;
        }
        int known = Math.max(Math.min(index, batches - 1), batches - RING + 1);
        long batchPeriod = framePeriodNs * batch;
        long time = captured[Math.max(0, known) % RING] + (index - known) * batchPeriod + within * framePeriodNs;
        if (within == 0 && known == index) {
            checkOrder(nowNs - reported[index % RING], batchPeriod);
        }
        return time;
    }

    private void checkOrder(long delay, long batchPeriod) {
        delaySum += delay;
        if (++delayCount * batch < CHECK_FRAMES) {
            return;
        }
        long mean = delaySum / delayCount;
        delaySum = 0;
        delayCount = 0;
        if (++checks <= 2) {
            normalDelay = mean; // the first check still sees the pipeline filling up
            return;
        }
        double lost = (mean - normalDelay) / (double) batchPeriod;
        if (Math.abs(lost) > 0.8) {
            skippedBatches += (int) Math.round(lost);
        }
    }
}
