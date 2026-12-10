//! A single low-frequency observer for terminal and durable redirected progress.
use std::{io::Write, sync::mpsc, thread, time::{Duration, Instant}};
use vork_slang::progress;

pub struct Monitor {
    stop: mpsc::Sender<bool>,
    worker: Option<thread::JoinHandle<()>>,
}
fn line(start: Instant) -> String {
    let (s, done, install_stage) = progress::snapshot_with_install_stage();
    let mut line = format!("[{:.0}s] {}", start.elapsed().as_secs_f64(), s.phase);
    if s.total > 0 {
        line.push_str(&format!(" {done}/{} ({:.0}%)", s.total, 100. * done as f64 / s.total as f64));
    }
    if let Some((current, target)) = s.simulation {
        line.push_str(&format!(" — simulating t={current:.3} of {target:.3} s"));
    }
    if let Some(stage) = install_stage {
        line.push_str(" — ");
        line.push_str(stage);
    }
    let show_samples = s.samples_total > 0 && matches!(s.phase, progress::Phase::Render(_));
    if show_samples {
        line.push_str(&format!("; sample passes recorded {}/{}, GPU completed {}/{}{}", s.samples_recorded, s.samples_total, s.samples_done.load(std::sync::atomic::Ordering::Relaxed).min(s.samples_total), s.samples_total,
            if s.samples_recorded == s.samples_total { "; waiting for GPU/output" } else { "" }));
    }
    if show_samples && !s.medium_majorants.is_empty() {
        let mut media = s.medium_majorants.iter().collect::<Vec<_>>();
        media.sort_by(|a, b| b.1.total_cmp(a.1));
        let listed = media.iter().take(3).map(|(name, value)| format!("{name:?} {}", progress::significant(**value)))
            .collect::<Vec<_>>().join(", ");
        let more = if media.len() > 3 { format!(" and {} more", media.len() - 3) } else { String::new() };
        line.push_str(&format!("; medium extinction majorant per world metre: {listed}{more}"));
    }
    let compiling = s.shaders_started > s.shaders_done || s.pipelines_started > s.pipelines_done;
    if (s.shaders_started > 0 || s.pipelines_started > 0) && (compiling || s.total == 0) {
        line.push_str(&format!("; shader jobs {}/{}; driver pipelines {}/{} complete (discovered so far)",
            s.shaders_done, s.shaders_started, s.pipelines_done, s.pipelines_started));
    }
    line
}
impl Monitor {
    pub fn start(phase: progress::Phase) -> Self {
        let collection = progress::enable(phase);
        let (stop, receive) = mpsc::channel();
        let start = Instant::now();
        // Print before spawning so even initialization is visibly underway.
        let _ = writeln!(std::io::stderr(), "{}", line(start));
        let worker = thread::spawn(move || {
            let _collection = collection;
            let interval = Duration::from_secs(5);
            loop {
                let finished = match receive.recv_timeout(interval) {
                    Ok(success) => Some(success),
                    Err(mpsc::RecvTimeoutError::Disconnected) => Some(false),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                };
                let mut stderr = std::io::stderr().lock();
                let suffix = if let Some(success) = finished {
                    if success { "; done" } else { "; failed" }
                } else { "" };
                let _ = writeln!(stderr, "{}{suffix}", line(start));
                let _ = stderr.flush();
                if finished.is_some() { break; }
            }
        });
        Self { stop, worker: Some(worker) }
    }
    pub fn finish(mut self) { self.join(true); }
    fn join(&mut self, success: bool) {
        if let Some(worker) = self.worker.take() {
            let _ = self.stop.send(success);
            let _ = worker.join();
        }
    }
}
impl Drop for Monitor { fn drop(&mut self) { self.join(false); } }
