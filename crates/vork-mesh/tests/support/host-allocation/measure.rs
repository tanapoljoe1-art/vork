// Shared by isolated Linux builder tests. Resolve the hooks before taking
// the baseline so the dynamic loader's bookkeeping is outside the interval.
use std::{
    ffi::{c_char, c_void},
    path::{Path, PathBuf},
    process::Command,
};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

pub struct Heap {
    begin: unsafe extern "C" fn() -> usize,
    read: unsafe extern "C" fn(*mut usize, *mut usize),
}

impl Heap {
    pub fn baseline(&self) -> usize {
        unsafe { (self.begin)() }
    }

    pub fn read(&self) -> (usize, usize) {
        let (mut live, mut peak) = (0, 0);
        unsafe { (self.read)(&mut live, &mut peak) };
        (live, peak)
    }
}

fn compile_probe(directory: &Path) -> PathBuf {
    let library = directory.join("count.so");
    let source = directory.join("count.c");
    std::fs::write(&source, include_bytes!("count.c")).unwrap();
    assert!(
        Command::new("cc")
            .args(["-O2", "-fPIC", "-shared", "-pthread", "-o"])
            .arg(&library)
            .arg(source)
            .status()
            .unwrap()
            .success()
    );
    library
}

pub fn isolated(name: &str, measure: impl FnOnce(Heap)) {
    if std::env::var_os("VORK_TEST_HEAP_CHILD").is_some() {
        unsafe {
            let begin = dlsym(std::ptr::null_mut(), c"vork_test_heap_begin".as_ptr());
            let read = dlsym(std::ptr::null_mut(), c"vork_test_heap_read".as_ptr());
            assert!(!begin.is_null() && !read.is_null());
            measure(Heap {
                begin: std::mem::transmute(begin),
                read: std::mem::transmute(read),
            });
        }
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let library = compile_probe(directory.path());
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env("VORK_TEST_HEAP_CHILD", "1")
        .env("LD_PRELOAD", library)
        .output()
        .unwrap();
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "{output:?}"
    );
}

/// Exercises the recorder independently of Rust's allocator. The worker is
/// already running at the baseline and remains alive until after the read.
#[test]
fn native_worker_realloc_is_charged_by_live_delta() {
    use std::sync::atomic::{AtomicU32, Ordering};
    unsafe extern "C" {
        fn malloc(size: usize) -> *mut c_void;
        fn realloc(pointer: *mut c_void, size: usize) -> *mut c_void;
        fn free(pointer: *mut c_void);
    }
    let name = format!(
        "{}::native_worker_realloc_is_charged_by_live_delta",
        module_path!().split_once("::").unwrap().1
    );
    isolated(&name, |heap| {
        let step = AtomicU32::new(0);
        let wait = |n| {
            while step.load(Ordering::Acquire) != n {
                std::thread::yield_now();
            }
        };
        std::thread::scope(|scope| {
            scope.spawn(|| unsafe {
                step.store(1, Ordering::Release);
                wait(2);
                let p = malloc(4096);
                assert!(!p.is_null());
                let p = realloc(p, 16384);
                assert!(!p.is_null());
                std::hint::black_box(p);
                step.store(3, Ordering::Release);
                wait(4);
                free(p);
                step.store(5, Ordering::Release);
                wait(6);
            });
            wait(1);
            let baseline = heap.baseline();
            step.store(2, Ordering::Release);
            wait(3);
            let allocated = heap.read();
            step.store(4, Ordering::Release);
            wait(5);
            let released = heap.read();
            step.store(6, Ordering::Release);
            assert_eq!(allocated, (baseline + 16384, baseline + 16384));
            assert_eq!(released, (baseline, baseline + 16384));
        });
    });
}

/// Drives the preloaded probe from a process that controls both the main
/// (excluded harness) thread and a spawned worker thread, checking cross-thread
/// free, successful and failed realloc, and pre-baseline harness bookkeeping.
#[test]
fn excluded_harness_thread_tracks_cross_thread_free_and_realloc() {
    let directory = tempfile::tempdir().unwrap();
    let library = compile_probe(directory.path());
    let driver_source = directory.path().join("driver.c");
    let driver_binary = directory.path().join("driver");
    std::fs::write(
        &driver_source,
        r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef size_t (*begin_fn)(void);
typedef void (*read_fn)(size_t *, size_t *);

static begin_fn heap_begin;
static read_fn heap_read;
static void *(*volatile alloc_fn)(size_t) = malloc;
static void *(*volatile realloc_fn)(void *, size_t) = realloc;
static void (*volatile free_fn)(void *) = free;

static atomic_int step = 0;
static void *shared_ptr = NULL;

static void wait_step(int expected) {
    while (atomic_load_explicit(&step, memory_order_acquire) != expected) {
        sched_yield();
    }
}

static void check_eq(const char *label, size_t got_live, size_t got_peak,
                     size_t want_live, size_t want_peak) {
    if (got_live != want_live || got_peak != want_peak) {
        fprintf(stderr, "%s: got (%zu, %zu), expected (%zu, %zu)\n",
                label, got_live, got_peak, want_live, want_peak);
        _exit(1);
    }
}

static void *worker(void *arg) {
    (void)arg;
    size_t live, peak, baseline;

    void *pre_worker = alloc_fn(512);
    if (!pre_worker) _exit(2);

    // 1. Pre-baseline harness bookkeeping freed/reallocated on main does not
    // perturb live or peak, nor does freeing a main allocation on the worker.
    baseline = heap_begin();
    atomic_store_explicit(&step, 1, memory_order_release);
    wait_step(2);
    heap_read(&live, &peak);
    check_eq("pre-baseline harness bookkeeping", live, peak, baseline, baseline);
    free_fn(shared_ptr);
    shared_ptr = NULL;
    heap_read(&live, &peak);
    check_eq("worker frees main allocation", live, peak, baseline, baseline);

    // 2. Worker malloc freed on excluded main thread must release live bytes
    // and not inflate peak on subsequent worker allocations.
    baseline = heap_begin();
    shared_ptr = alloc_fn(4096);
    if (!shared_ptr) _exit(3);
    heap_read(&live, &peak);
    check_eq("worker malloc before main free", live, peak, baseline + 4096, baseline + 4096);
    atomic_store_explicit(&step, 3, memory_order_release);
    wait_step(4);
    heap_read(&live, &peak);
    check_eq("after main free of worker ptr", live, peak, baseline, baseline + 4096);
    void *next = alloc_fn(4096);
    if (!next) _exit(4);
    heap_read(&live, &peak);
    check_eq("next worker malloc after main free", live, peak, baseline + 4096, baseline + 4096);
    free_fn(next);
    heap_read(&live, &peak);
    check_eq("worker free after main free", live, peak, baseline, baseline + 4096);

    // 3a. Worker malloc reallocated (grow) on excluded main thread releases
    // the worker's bytes and does not charge the harness allocation.
    baseline = heap_begin();
    shared_ptr = alloc_fn(4096);
    if (!shared_ptr) _exit(5);
    atomic_store_explicit(&step, 5, memory_order_release);
    wait_step(6);
    heap_read(&live, &peak);
    check_eq("after main realloc grow", live, peak, baseline, baseline + 4096);
    next = alloc_fn(4096);
    if (!next) _exit(6);
    heap_read(&live, &peak);
    check_eq("next worker malloc after main realloc grow", live, peak, baseline + 4096, baseline + 4096);
    free_fn(next);
    heap_read(&live, &peak);
    check_eq("worker free after main realloc grow", live, peak, baseline, baseline + 4096);

    // 3b. Worker malloc shrunk on main (may be in-place), then freed on worker.
    baseline = heap_begin();
    shared_ptr = alloc_fn(4096);
    if (!shared_ptr) _exit(7);
    atomic_store_explicit(&step, 7, memory_order_release);
    wait_step(8);
    heap_read(&live, &peak);
    check_eq("after main realloc shrink", live, peak, baseline, baseline + 4096);
    free_fn(shared_ptr);
    shared_ptr = NULL;
    heap_read(&live, &peak);
    check_eq("worker frees main-shrunk ptr", live, peak, baseline, baseline + 4096);

    // 3c. Worker malloc freed via realloc(ptr, 0) on excluded main thread.
    baseline = heap_begin();
    shared_ptr = alloc_fn(4096);
    if (!shared_ptr) _exit(8);
    atomic_store_explicit(&step, 9, memory_order_release);
    wait_step(10);
    heap_read(&live, &peak);
    check_eq("after main realloc to zero", live, peak, baseline, baseline + 4096);

    // 4. Failed realloc on excluded main thread leaves worker bytes live and
    // tracked until the original pointer is actually freed.
    baseline = heap_begin();
    shared_ptr = alloc_fn(4096);
    if (!shared_ptr) _exit(9);
    atomic_store_explicit(&step, 11, memory_order_release);
    wait_step(12);
    heap_read(&live, &peak);
    check_eq("after failed main realloc", live, peak, baseline + 4096, baseline + 4096);
    next = alloc_fn(2048);
    if (!next) _exit(10);
    heap_read(&live, &peak);
    check_eq("worker malloc while failed-realloc ptr live", live, peak, baseline + 6144, baseline + 6144);
    free_fn(next);
    heap_read(&live, &peak);
    check_eq("worker free while failed-realloc ptr live", live, peak, baseline + 4096, baseline + 6144);
    atomic_store_explicit(&step, 13, memory_order_release);
    wait_step(14);
    heap_read(&live, &peak);
    check_eq("after main frees failed-realloc ptr", live, peak, baseline, baseline + 6144);

    // 5. Reverse direction: main allocates, worker tries failed realloc then
    // succeeds, then main frees.
    baseline = heap_begin();
    atomic_store_explicit(&step, 15, memory_order_release);
    wait_step(16);
    heap_read(&live, &peak);
    check_eq("main alloc before worker realloc", live, peak, baseline, baseline);
    if (realloc_fn(shared_ptr, SIZE_MAX) != NULL) _exit(11);
    heap_read(&live, &peak);
    check_eq("failed worker realloc of main ptr", live, peak, baseline, baseline);
    void *grown = realloc_fn(shared_ptr, 8192);
    if (!grown) _exit(12);
    shared_ptr = grown;
    heap_read(&live, &peak);
    check_eq("worker realloc of main ptr", live, peak, baseline + 8192, baseline + 8192);
    atomic_store_explicit(&step, 17, memory_order_release);
    wait_step(18);
    heap_read(&live, &peak);
    check_eq("main free of worker-reallocated ptr", live, peak, baseline, baseline + 8192);

    // 6. Freeing pre-baseline worker allocation subtracts its bytes; freeing
    // pre-baseline main allocation does not.
    free_fn(pre_worker);
    atomic_store_explicit(&step, 19, memory_order_release);
    wait_step(20);
    heap_read(&live, &peak);
    check_eq("pre-baseline cleanup", live, peak, baseline - 512, baseline + 8192);

    return NULL;
}

int main(void) {
    heap_begin = (begin_fn)dlsym(RTLD_DEFAULT, "vork_test_heap_begin");
    heap_read = (read_fn)dlsym(RTLD_DEFAULT, "vork_test_heap_read");
    if (!heap_begin || !heap_read) _exit(20);

    void *pre_main_free = alloc_fn(256);
    void *pre_main_realloc = alloc_fn(128);
    if (!pre_main_free || !pre_main_realloc) _exit(21);

    pthread_t th;
    if (pthread_create(&th, NULL, worker, NULL) != 0) _exit(22);

    // Step 1 -> 2: pre-baseline harness free/realloc + post-baseline main alloc.
    wait_step(1);
    free_fn(pre_main_free);
    pre_main_realloc = realloc_fn(pre_main_realloc, 1024);
    if (!pre_main_realloc) _exit(23);
    void *post_main = alloc_fn(2048);
    if (!post_main) _exit(24);
    free_fn(post_main);
    shared_ptr = alloc_fn(384);
    if (!shared_ptr) _exit(25);
    atomic_store_explicit(&step, 2, memory_order_release);

    // Step 3 -> 4: main frees worker allocation.
    wait_step(3);
    free_fn(shared_ptr);
    shared_ptr = NULL;
    atomic_store_explicit(&step, 4, memory_order_release);

    // Step 5 -> 6: main grows worker allocation via realloc and frees it.
    wait_step(5);
    void *grown = realloc_fn(shared_ptr, 16384);
    if (!grown) _exit(26);
    free_fn(grown);
    shared_ptr = NULL;
    atomic_store_explicit(&step, 6, memory_order_release);

    // Step 7 -> 8: main shrinks worker allocation via realloc; worker frees it.
    wait_step(7);
    shared_ptr = realloc_fn(shared_ptr, 1024);
    if (!shared_ptr) _exit(27);
    atomic_store_explicit(&step, 8, memory_order_release);

    // Step 9 -> 10: main frees worker allocation via realloc(ptr, 0).
    wait_step(9);
    void *zero = realloc_fn(shared_ptr, 0);
    if (zero) free_fn(zero);
    shared_ptr = NULL;
    atomic_store_explicit(&step, 10, memory_order_release);

    // Step 11 -> 12: failed realloc on main preserves worker pointer.
    wait_step(11);
    if (realloc_fn(shared_ptr, SIZE_MAX) != NULL) _exit(28);
    atomic_store_explicit(&step, 12, memory_order_release);

    // Step 13 -> 14: main frees the pointer after failed realloc.
    wait_step(13);
    free_fn(shared_ptr);
    shared_ptr = NULL;
    atomic_store_explicit(&step, 14, memory_order_release);

    // Step 15 -> 16: main allocates for worker realloc test.
    wait_step(15);
    shared_ptr = alloc_fn(2048);
    if (!shared_ptr) _exit(29);
    atomic_store_explicit(&step, 16, memory_order_release);

    // Step 17 -> 18: main frees worker-reallocated block.
    wait_step(17);
    free_fn(shared_ptr);
    shared_ptr = NULL;
    atomic_store_explicit(&step, 18, memory_order_release);

    // Step 19 -> 20: main frees pre-baseline harness allocation.
    wait_step(19);
    free_fn(pre_main_realloc);
    atomic_store_explicit(&step, 20, memory_order_release);

    if (pthread_join(th, NULL) != 0) _exit(30);

    // 7. Calling heap_begin directly on main_thread measures main allocations.
    size_t baseline = heap_begin();
    void *main_buf = alloc_fn(4096);
    if (!main_buf) _exit(31);
    size_t live, peak;
    heap_read(&live, &peak);
    check_eq("main-thread baseline malloc", live, peak, baseline + 4096, baseline + 4096);
    free_fn(main_buf);
    heap_read(&live, &peak);
    check_eq("main-thread baseline free", live, peak, baseline, baseline + 4096);
    return 0;
}
"#,
    )
    .unwrap();
    assert!(
        Command::new("cc")
            .args(["-O2", "-pthread", "-o"])
            .arg(&driver_binary)
            .arg(&driver_source)
            .arg("-ldl")
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&driver_binary)
        .env("LD_PRELOAD", &library)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "driver failed: status={:?}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}
