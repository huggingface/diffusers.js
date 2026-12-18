/** Mark each submission and report elapsed time when the GPU finishes, without blocking generation. */
export function startGpuTimer(queueIdle: () => Promise<void>) {
  let previous = 0;
  function mark(onDone?: (ms: number) => void) {
    const submitted = performance.now();
    void queueIdle().then(() => {
      const done = performance.now();
      // Exclude both earlier work in the queue and idle time between submissions.
      const elapsed = done - Math.max(previous, submitted);
      previous = done;
      onDone?.(elapsed);
    }).catch(() => { /* The device may have been released. */ });
  }
  mark(); // Exclude work already in the queue when timing starts.
  return mark;
}
