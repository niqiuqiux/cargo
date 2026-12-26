//! Cross-process global concurrency and memory admission control.
//!
//! Coordinates concurrent `cargo` invocations across worktrees, terminals, IDEs,
//! and coding agents on the same machine without a background daemon or system
//! service:
//!
//! * **Crash-safe slot pool (`slot-NNN.lock` + `slot-NNN.meta`)**: Each active
//!   participating Dirty build job holds an OS advisory exclusive lock on a slot
//!   file under `{cargo-cache-home}/.admission/` (outside `targets/`, so
//!   `build_dir_gc` and `cargo clean` never touch it). Lock files are created
//!   lazily and never unlinked, truncated, or renamed during normal operation.
//!   If a `cargo` process crashes or receives `SIGKILL`, the OS kernel
//!   immediately reclaims its Cargo-owned slot locks without stale ledger
//!   cleanup. (On parent-only `SIGKILL`, any briefly surviving child compiler
//!   process is still reflected in live OS available memory.)
//! * **Non-blocking coordinator lock (`admission.lock`)**: Held only for the
//!   short probe-and-claim critical section (never across OS memory probing,
//!   sleeps, or compiler execution). `try_acquire*` uses non-blocking
//!   `try_lock_exclusive` on `admission.lock` so a slow peer can never block
//!   Cargo's main message-draining thread.
//! * **Heuristic memory admission (predictive, not a kernel OOM guarantee)**:
//!   1. **Estimated aggregate peak budget**: total reserved memory across live
//!      slots plus this unit's estimate must fit within
//!      `effective_total * max_memory_percent / 100`.
//!   2. **Live pressure and startup burst guard**: `effective_avail` (host &
//!      Linux cgroup v2 ancestor minimum) must cover `min_free_memory`, this
//!      unit's estimate, and a linearly decaying ramp (`RAMP_WINDOW = 10s`) of
//!      recently admitted peers.
//!   3. **Global idle forward progress**: when `live_slots == 0` and no local
//!      nested-bypass job is executing, at least one job is admitted even under
//!      external memory pressure or oversized estimates so builds never
//!      livelock.
//! * **Per-unit historical peak RSS (`unit-memory.tsv`)**: Learned from `wait4`
//!   / `GetProcessMemoryInfo` `peak_rss` independently of `-Zmem-stats` and
//!   `--timings` (failed builds never shrink estimates), merged atomically via
//!   read-modify-write under `history.lock` once at build end.
//! * **Nested Cargo pragmatic exception**: Spawned `rustc`, `rustdoc`, and
//!   `build.rs` processes receive `__CARGO_FORK_ADMISSION_NESTED=1` (explicitly
//!   cleared for ordinary target/test executables). Each nested Cargo scheduler
//!   receives at most one concurrent bypass entitlement (so `max-jobs = 1` +
//!   nested Cargo in a build script never self-deadlocks), while additional
//!   concurrent dirty jobs in that nested Cargo still go through normal
//!   admission and jobserver limits.
//! * **Cooperative scope**: Limits participating Dirty Cargo compilation jobs
//!   across processes sharing the same admission domain (each process enforces
//!   its own configured limits against shared live usage); does not govern
//!   internal compiler/linker threads or post-build test execution.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::available_parallelism;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::bail;
use cargo_util::collections::{HashMap, HashSet};
use cargo_util::paths;
use cargo_util_config::schema::{AdmissionMaxJobsConfig, BuildAdmissionConfig};
use tracing::{debug, warn};

use crate::GlobalContext;
use crate::compiler::{BuildContext, CompileMode, Unit};
use crate::util::CargoResult;
use crate::util::flock;
use crate::workspace::{TargetKind, features};

/// Environment variable injected into `rustc`, `rustdoc`, and `build.rs` child
/// processes when admission is active, allowing a nested Cargo one concurrent
/// bypass entitlement to avoid self-deadlock under `max-jobs = 1`.
pub const ADMISSION_NESTED_ENV: &str = "__CARGO_FORK_ADMISSION_NESTED";

/// Optional override for the admission state directory (useful for tests or
/// custom per-domain partitioning).
pub const ADMISSION_DIR_ENV: &str = "CARGO_ADMISSION_DIR";

/// Hard upper bound on slot indices supported by the lock ledger.
pub const MAX_SLOTS: usize = 256;

/// Duration over which a newly admitted peer's memory reservation linearly
/// decays from 100% to 0% in the live pressure & startup burst guard.
const RAMP_WINDOW: Duration = Duration::from_secs(10);

/// Duration after which a memory-deferred top-priority dirty job stops
/// allowing smaller local jobs to jump ahead of it (best-effort local
/// starvation mitigation).
pub const STARVATION_THRESHOLD: Duration = Duration::from_secs(3);

/// Delay before displaying an admission wait status in the progress bar so
/// transient contention produces no visual noise.
pub const WAIT_PROGRESS_DELAY: Duration = Duration::from_millis(500);

const MAX_HISTORY_ENTRIES: usize = 4096;
const DEFAULT_UNIT_MEMORY_BYTES: u64 = 512 * 1024 * 1024;
const MIN_UNIT_MEMORY_BYTES: u64 = 32 * 1024 * 1024;
const DEFAULT_MAX_MEMORY_PERCENT: u32 = 85;
const MIN_AUTO_FREE_MEMORY: u64 = 256 * 1024 * 1024;
const MAX_AUTO_FREE_MEMORY: u64 = 4 * 1024 * 1024 * 1024;

const COORDINATOR_LOCK_FILE: &str = "admission.lock";
const PROBE_LOCK_FILE: &str = "probe.lock";
const HISTORY_LOCK_FILE: &str = "history.lock";
const HISTORY_FILE: &str = "unit-memory.tsv";
const META_VERSION: &str = "v1";
const HISTORY_HEADER: &str = "# cargo-admission-history v1";

/// Snapshot of effective system (and cgroup, if applicable) memory in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemMemory {
    pub total: u64,
    pub available: u64,
}

type MemoryProbe = Arc<dyn Fn() -> Option<SystemMemory> + Send + Sync>;

/// Configured floor for available memory before admitting additional jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinFreeMemory {
    Auto,
    Disabled,
    Bytes(u64),
}

impl MinFreeMemory {
    /// Resolves the free-memory floor against `total_mem`.
    ///
    /// `"auto"` uses 10% of effective total memory, clamped to
    /// `256 MiB..=4 GiB` and capped at 25% of `total_mem` so small containers
    /// are not permanently serialized.
    pub fn resolve(self, total_mem: u64) -> u64 {
        match self {
            MinFreeMemory::Auto => {
                let tenth = total_mem / 10;
                let quarter = total_mem / 4;
                tenth
                    .clamp(MIN_AUTO_FREE_MEMORY, MAX_AUTO_FREE_MEMORY)
                    .min(quarter)
            }
            MinFreeMemory::Disabled => 0,
            MinFreeMemory::Bytes(b) => b,
        }
    }
}

/// Reason why a Dirty job was deferred by cross-process admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitReason {
    CoordinatorBusy,
    CpuSlots {
        live: usize,
        max: usize,
    },
    MemoryBudget {
        reserved: u64,
        needed: u64,
        budget: u64,
    },
    MemoryPressure {
        available: u64,
        needed: u64,
        floor: u64,
    },
    UnknownLiveReservation,
}

impl WaitReason {
    pub fn is_memory(&self) -> bool {
        matches!(
            self,
            WaitReason::MemoryBudget { .. }
                | WaitReason::MemoryPressure { .. }
                | WaitReason::UnknownLiveReservation
        )
    }

    pub fn short_label(&self) -> &'static str {
        match self {
            WaitReason::CoordinatorBusy => "coordinator",
            WaitReason::CpuSlots { .. } => "slots",
            WaitReason::MemoryBudget { .. } => "reservation cap",
            WaitReason::MemoryPressure { .. } => "available memory",
            WaitReason::UnknownLiveReservation => "live reservation",
        }
    }
}

impl fmt::Display for WaitReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WaitReason::CoordinatorBusy => f.write_str("coordinator"),
            WaitReason::CpuSlots { live, max } => write!(f, "slots ({live}/{max})"),
            WaitReason::MemoryBudget { .. } => f.write_str("reservation cap"),
            WaitReason::MemoryPressure { .. } => f.write_str("available memory"),
            WaitReason::UnknownLiveReservation => f.write_str("live reservation"),
        }
    }
}

/// Result of attempting to acquire an admission permit.
#[derive(Debug)]
pub enum AdmissionDecision {
    Granted(AdmissionPermit),
    Deferred(WaitReason),
}

/// Result of attempting to admit one candidate from a prioritized slice in a
/// single coordinator scan.
#[derive(Debug)]
pub enum CandidateAdmission {
    Granted {
        candidate_pos: usize,
        permit: AdmissionPermit,
    },
    Deferred(WaitReason),
}

/// Per-unit memory estimation key and predicted size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitEstimate {
    pub key: String,
    pub estimated_bytes: u64,
    pub label: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HistoryEntry {
    peak_bytes: u64,
    last_seen_secs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ObservedPeak {
    peak_bytes: u64,
    succeeded: bool,
}

/// Owned, non-cloneable admission permit released automatically on drop.
pub struct AdmissionPermit {
    kind: PermitKind,
}

enum PermitKind {
    Slot {
        /// Held for the lifetime of the permit; unlocked immediately by the OS
        /// on drop or process termination. Dropped BEFORE removing `slot_index`
        /// from `controller.in_process_held_slots`.
        lock: Option<File>,
        slot_index: usize,
        controller: Arc<AdmissionController>,
    },
    NestedBypass {
        controller: Arc<AdmissionController>,
    },
    FailOpen,
}

impl fmt::Debug for AdmissionPermit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            PermitKind::Slot { slot_index, .. } => f
                .debug_struct("AdmissionPermit::Slot")
                .field("slot_index", slot_index)
                .finish(),
            PermitKind::NestedBypass { .. } => f.write_str("AdmissionPermit::NestedBypass"),
            PermitKind::FailOpen => f.write_str("AdmissionPermit::FailOpen"),
        }
    }
}

impl Drop for AdmissionPermit {
    fn drop(&mut self) {
        match &mut self.kind {
            PermitKind::Slot {
                lock,
                slot_index,
                controller,
            } => {
                // Unlock OS handle FIRST, then clear in-process tracker so a
                // peer thread in this process never observes the slot as free
                // in `in_process_held_slots` while the OS lock is still held.
                if let Some(file) = lock.take() {
                    let _ = flock::unlock(&file);
                    drop(file);
                }
                if let Ok(mut held) = controller.in_process_held_slots.lock() {
                    held.remove(slot_index);
                }
            }
            PermitKind::NestedBypass { controller } => {
                controller
                    .local_untracked_executing
                    .fetch_sub(1, Ordering::AcqRel);
                controller
                    .nested_bypass_in_use
                    .store(false, Ordering::Release);
            }
            PermitKind::FailOpen => {}
        }
    }
}

/// Cross-process global concurrency and memory admission controller.
pub struct AdmissionController {
    dir: PathBuf,
    max_jobs: usize,
    min_free_memory: MinFreeMemory,
    max_memory_percent: u32,
    default_unit_memory: u64,
    package_memory: HashMap<String, u64>,
    is_nested: bool,
    memory_enabled: bool,
    memory_probe: MemoryProbe,

    /// Intra-process serializer acquired BEFORE probing `admission.lock`.
    coordinator_mu: Mutex<()>,
    /// Slot indices currently held by this process (never locked across I/O
    /// or sleeps; always acquired inside `coordinator_mu` or during Drop).
    in_process_held_slots: Mutex<HashSet<usize>>,
    /// Number of locally executing Dirty jobs holding an untracked
    /// `NestedBypass` permit (used in `global_idle` checks).
    local_untracked_executing: AtomicUsize,
    /// Whether this nested Cargo's single pragmatic bypass entitlement is
    /// currently in use.
    nested_bypass_in_use: AtomicBool,
    /// Latched on permanent runtime I/O errors so the controller degrades
    /// cleanly to fail-open without infinite retries.
    failed_open: AtomicBool,

    /// Cached per-unit historical peak RSS (loaded best-effort on init).
    history: Mutex<HashMap<String, HistoryEntry>>,
    /// Samples observed during this build to merge on flush.
    recorded_samples: Mutex<HashMap<String, ObservedPeak>>,
}

impl fmt::Debug for AdmissionController {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmissionController")
            .field("dir", &self.dir)
            .field("max_jobs", &self.max_jobs)
            .field("min_free_memory", &self.min_free_memory)
            .field("max_memory_percent", &self.max_memory_percent)
            .field("default_unit_memory", &self.default_unit_memory)
            .field("is_nested", &self.is_nested)
            .field("memory_enabled", &self.memory_enabled)
            .finish()
    }
}

struct CoordinatorGuard {
    _file: File,
}

impl Drop for CoordinatorGuard {
    fn drop(&mut self) {
        let _ = flock::unlock(&self._file);
    }
}

enum CoordinatorLockAttempt {
    Acquired(CoordinatorGuard),
    Busy,
    Error(io::Error),
}

struct LiveScan {
    live_slots: usize,
    total_reserved: u64,
    recent_unmaterialized: u64,
    has_unknown_live_meta: bool,
    candidate_slot: Option<(usize, File)>,
}

impl AdmissionController {
    /// Initializes cross-process admission from Cargo configuration.
    ///
    /// Checks `features::is_fork_defaults_disabled()` FIRST: when disabled,
    /// performs zero directory creation, lock probing, telemetry, or env
    /// injection and returns `Ok(None)`. Invalid config values return `Err`.
    /// Unsupported filesystems or platforms without verified independent-handle
    /// locks fail open (`Ok(None)`) with a single warning.
    pub fn try_new(gctx: &GlobalContext) -> CargoResult<Option<Arc<Self>>> {
        if features::is_fork_defaults_disabled() {
            return Ok(None);
        }

        // Disable on platforms where `util/flock.rs` uses process-scoped fcntl
        // locks rather than independent per-open-handle locks.
        #[cfg(any(target_os = "solaris", target_os = "illumos"))]
        {
            let _ = gctx;
            debug!("cross-process admission disabled on process-scoped fcntl platform");
            return Ok(None);
        }

        // Lazily deserialize `[build.admission]` AFTER the fork-isolation gate
        // so `CARGO_FORK_ISOLATED=1` builds are completely unaffected even by
        // type-invalid `[build.admission]` entries in user/project config.
        let cfg_owned: Option<BuildAdmissionConfig> = gctx.get(["build", "admission"])?;
        let cfg = cfg_owned.as_ref();
        if let Some(c) = cfg {
            if c.enabled == Some(false) {
                return Ok(None);
            }
        }

        let max_jobs = parse_max_jobs(cfg.and_then(|c| c.max_jobs.as_ref()))?;
        let memory_opt = cfg.and_then(|c| c.memory).unwrap_or(true);
        let min_free_memory =
            parse_min_free_memory(cfg.and_then(|c| c.min_free_memory.as_deref()))?;
        let max_memory_percent = parse_max_memory_percent(cfg.and_then(|c| c.max_memory_percent))?;
        let default_unit_memory =
            parse_default_unit_memory(cfg.and_then(|c| c.default_unit_memory.as_deref()))?;
        let package_memory = parse_package_memory(cfg)?;

        let dir = match gctx.get_env_os(ADMISSION_DIR_ENV) {
            Some(v) if !v.is_empty() => PathBuf::from(v),
            _ => gctx.cargo_home().as_path_unlocked().join(".admission"),
        };

        let is_nested = gctx
            .get_env_os(ADMISSION_NESTED_ENV)
            .is_some_and(|v| !v.is_empty() && v != "0");

        let memory_probe: MemoryProbe = Arc::new(probe_system_memory);
        let memory_enabled = memory_opt && memory_probe().is_some();

        Self::init_with_probe(
            dir,
            max_jobs,
            min_free_memory,
            max_memory_percent,
            default_unit_memory,
            package_memory,
            is_nested,
            memory_enabled,
            memory_probe,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn init_with_probe(
        dir: PathBuf,
        max_jobs: usize,
        min_free_memory: MinFreeMemory,
        max_memory_percent: u32,
        default_unit_memory: u64,
        package_memory: HashMap<String, u64>,
        is_nested: bool,
        memory_enabled: bool,
        memory_probe: MemoryProbe,
    ) -> CargoResult<Option<Arc<Self>>> {
        if let Err(e) = paths::create_dir_all_excluded_from_backups_atomic(&dir) {
            warn!(
                "cross-process admission disabled: failed to create `{}`: {e}",
                dir.display()
            );
            return Ok(None);
        }

        if flock::is_on_nfs_mount(&dir) {
            warn!(
                "cross-process admission disabled: `{}` appears to be on NFS",
                dir.display()
            );
            return Ok(None);
        }

        // Strict independent-handle lock capability probe using a dedicated
        // probe file (never touching live slot locks). Confirms two distinct
        // opens of the same file conflict as expected before enabling.
        if let Err(reason) = verify_independent_handle_locking(&dir) {
            warn!(
                "cross-process admission disabled in `{}`: {reason}",
                dir.display()
            );
            return Ok(None);
        }

        let history = if memory_enabled {
            load_history_best_effort(&dir)
        } else {
            HashMap::default()
        };

        Ok(Some(Arc::new(Self {
            dir,
            max_jobs,
            min_free_memory,
            max_memory_percent,
            default_unit_memory,
            package_memory,
            is_nested,
            memory_enabled,
            memory_probe,
            coordinator_mu: Mutex::new(()),
            in_process_held_slots: Mutex::new(HashSet::default()),
            local_untracked_executing: AtomicUsize::new(0),
            nested_bypass_in_use: AtomicBool::new(false),
            failed_open: AtomicBool::new(false),
            history: Mutex::new(history),
            recorded_samples: Mutex::new(HashMap::default()),
        })))
    }

    /// Returns whether this controller is active and wants `peak_rss` captured
    /// for Dirty units.
    pub fn records_memory(&self) -> bool {
        self.memory_enabled && !self.failed_open.load(Ordering::Acquire)
    }

    pub fn max_jobs(&self) -> usize {
        self.max_jobs
    }

    /// Builds a stable per-unit memory estimation key and predicted peak RSS.
    ///
    /// Key excludes content hashes so editing source files reuses the crate's
    /// historical peak RSS across edits and worktrees.
    pub fn estimate_unit(&self, unit: &Unit, bcx: &BuildContext<'_, '_>) -> UnitEstimate {
        let pkg_raw = unit.pkg.name().as_str();
        let pkg_name = sanitize_field(pkg_raw);
        let target_kind = target_kind_bucket(unit.target.kind());
        let target_name = sanitize_field(unit.target.name());
        let mode_bucket = compile_mode_bucket(unit.mode);
        let profile_name = sanitize_field(unit.profile.name.as_str());
        let triple = sanitize_field(bcx.target_data.short_name(&unit.kind));
        let key = format!(
            "{pkg_name}\t{target_kind}\t{target_name}\t{mode_bucket}\t{profile_name}\t{triple}"
        );
        let label = format!("{pkg_name}({target_name}:{mode_bucket})");

        let from_history = self
            .history
            .lock()
            .ok()
            .and_then(|map| map.get(&key).map(|entry| entry.peak_bytes));

        let pkg_override = self.package_memory.get(pkg_raw).copied().map(|bytes| {
            // Scale package override cleanly for lighter check / build-script
            // modes while keeping build/test/doc at full configured size.
            match unit.mode {
                CompileMode::RunCustomBuild => (bytes / 4).max(MIN_UNIT_MEMORY_BYTES),
                CompileMode::Check { .. } => (bytes / 2).max(MIN_UNIT_MEMORY_BYTES),
                _ => bytes.max(MIN_UNIT_MEMORY_BYTES),
            }
        });

        let estimated_bytes = match (from_history, pkg_override) {
            (Some(hist), Some(floor)) => hist.max(floor).max(MIN_UNIT_MEMORY_BYTES),
            (Some(hist), None) => hist.max(MIN_UNIT_MEMORY_BYTES),
            (None, Some(floor)) => floor,
            (None, None) => {
                default_estimate_for_mode(self.default_unit_memory, unit.mode, unit.is_local())
            }
        };

        UnitEstimate {
            key,
            estimated_bytes,
            label,
        }
    }

    /// Attempts to acquire an admission permit for a single Dirty unit without
    /// blocking on contended slots, coordinator lock, or memory pressure.
    pub fn try_acquire(self: &Arc<Self>, est: &UnitEstimate) -> AdmissionDecision {
        match self.try_acquire_any(std::slice::from_ref(est)) {
            CandidateAdmission::Granted { permit, .. } => AdmissionDecision::Granted(permit),
            CandidateAdmission::Deferred(reason) => AdmissionDecision::Deferred(reason),
        }
    }

    /// Attempts to admit the first eligible candidate in `candidates` (ordered
    /// from highest priority to lowest) using a **single** OS memory probe and
    /// **single** coordinator/slot scan.
    ///
    /// Permanent filesystem/locking errors transition the controller to
    /// fail-open (logging once) and admit candidate 0 so builds never
    /// infinite-retry.
    pub fn try_acquire_any(self: &Arc<Self>, candidates: &[UnitEstimate]) -> CandidateAdmission {
        if candidates.is_empty() {
            return CandidateAdmission::Deferred(WaitReason::CpuSlots {
                live: 0,
                max: self.max_jobs,
            });
        }
        if self.failed_open.load(Ordering::Acquire) {
            return CandidateAdmission::Granted {
                candidate_pos: 0,
                permit: AdmissionPermit {
                    kind: PermitKind::FailOpen,
                },
            };
        }

        // Pragmatic nested Cargo entitlement: at most one concurrent bypass
        // permit per nested scheduler so `max-jobs = 1` + nested build scripts
        // cannot self-deadlock.
        if self.is_nested
            && self
                .nested_bypass_in_use
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            self.local_untracked_executing
                .fetch_add(1, Ordering::AcqRel);
            return CandidateAdmission::Granted {
                candidate_pos: 0,
                permit: AdmissionPermit {
                    kind: PermitKind::NestedBypass {
                        controller: Arc::clone(self),
                    },
                },
            };
        }

        // Probe OS/cgroup memory OUTSIDE the coordinator lock so `/proc` or
        // sysctl calls never extend coordinator hold time.
        let probed_mem = if self.memory_enabled {
            (self.memory_probe)()
        } else {
            None
        };

        let Ok(_mu) = self.coordinator_mu.try_lock() else {
            return CandidateAdmission::Deferred(WaitReason::CoordinatorBusy);
        };

        let _coord = match self.try_lock_coordinator() {
            CoordinatorLockAttempt::Acquired(c) => c,
            CoordinatorLockAttempt::Busy => {
                return CandidateAdmission::Deferred(WaitReason::CoordinatorBusy);
            }
            CoordinatorLockAttempt::Error(e) => return self.trip_fail_open_candidate(&e),
        };

        let now_ms = monotonic_or_unix_ms();
        let scan = match self.scan_slots(now_ms, true) {
            Ok(s) => s,
            Err(e) => return self.trip_fail_open_candidate(&e),
        };

        let global_idle =
            scan.live_slots == 0 && self.local_untracked_executing.load(Ordering::Acquire) == 0;

        if global_idle {
            if let Some((slot_index, lock_file)) = scan.candidate_slot {
                return self.finalize_grant_candidate(
                    0,
                    slot_index,
                    lock_file,
                    &candidates[0],
                    now_ms,
                );
            }
        }

        if scan.live_slots >= self.max_jobs {
            if let Some((_, cand)) = scan.candidate_slot {
                let _ = flock::unlock(&cand);
            }
            return CandidateAdmission::Deferred(WaitReason::CpuSlots {
                live: scan.live_slots,
                max: self.max_jobs,
            });
        }

        let Some((slot_index, lock_file)) = scan.candidate_slot else {
            return CandidateAdmission::Deferred(WaitReason::CpuSlots {
                live: scan.live_slots,
                max: self.max_jobs,
            });
        };

        // If any LIVE slot has corrupt or missing metadata while memory
        // admission is enabled, conservatively defer additional memory-sensitive
        // admissions until that slot finishes instead of guessing a small size.
        if self.memory_enabled && probed_mem.is_some() && scan.has_unknown_live_meta {
            let _ = flock::unlock(&lock_file);
            return CandidateAdmission::Deferred(WaitReason::UnknownLiveReservation);
        }

        let mut head_wait: Option<WaitReason> = None;
        for (pos, est) in candidates.iter().enumerate() {
            match self.check_memory_limits(
                probed_mem,
                scan.total_reserved,
                scan.recent_unmaterialized,
                est.estimated_bytes,
            ) {
                None => {
                    return self.finalize_grant_candidate(pos, slot_index, lock_file, est, now_ms);
                }
                Some(reason) => {
                    if head_wait.is_none() {
                        head_wait = Some(reason);
                    }
                }
            }
        }

        let _ = flock::unlock(&lock_file);
        CandidateAdmission::Deferred(head_wait.unwrap_or(WaitReason::CpuSlots {
            live: scan.live_slots,
            max: self.max_jobs,
        }))
    }

    /// Read-only capacity hint used by `DrainState` after waking from deferral
    /// to decide whether requesting an additional jobserver token is plausible,
    /// without claiming a real slot or writing metadata.
    ///
    /// Returns `None` if at least one candidate appears admissible, or
    /// `Some(reason)` describing why admission would currently defer.
    pub fn capacity_hint(&self, candidates: &[UnitEstimate]) -> Option<WaitReason> {
        if candidates.is_empty() || self.failed_open.load(Ordering::Acquire) {
            return None;
        }
        if self.is_nested && !self.nested_bypass_in_use.load(Ordering::Acquire) {
            return None;
        }
        let probed_mem = if self.memory_enabled {
            (self.memory_probe)()
        } else {
            None
        };
        let Ok(_mu) = self.coordinator_mu.try_lock() else {
            return Some(WaitReason::CoordinatorBusy);
        };
        let _coord = match self.try_lock_coordinator() {
            CoordinatorLockAttempt::Acquired(c) => c,
            CoordinatorLockAttempt::Busy => return Some(WaitReason::CoordinatorBusy),
            CoordinatorLockAttempt::Error(_) => return None,
        };
        let now_ms = monotonic_or_unix_ms();
        let Ok(scan) = self.scan_slots(now_ms, false) else {
            return None;
        };
        if scan.live_slots == 0 && self.local_untracked_executing.load(Ordering::Acquire) == 0 {
            return None;
        }
        if scan.live_slots >= self.max_jobs {
            return Some(WaitReason::CpuSlots {
                live: scan.live_slots,
                max: self.max_jobs,
            });
        }
        if self.memory_enabled && probed_mem.is_some() && scan.has_unknown_live_meta {
            return Some(WaitReason::UnknownLiveReservation);
        }
        let mut head_wait = None;
        for est in candidates {
            match self.check_memory_limits(
                probed_mem,
                scan.total_reserved,
                scan.recent_unmaterialized,
                est.estimated_bytes,
            ) {
                None => return None,
                Some(reason) => {
                    if head_wait.is_none() {
                        head_wait = Some(reason);
                    }
                }
            }
        }
        head_wait
    }

    /// Records an observed peak RSS sample in memory for this build.
    ///
    /// Failed compilations can raise a historical estimate if they already
    /// spiked above it, but NEVER shrink an existing estimate (so a quick
    /// syntax error cannot poison future admissions for a large crate).
    pub fn observe_peak(&self, est: &UnitEstimate, peak_rss_bytes: u64, succeeded: bool) {
        if peak_rss_bytes == 0 || !self.memory_enabled {
            return;
        }
        let now_secs = unix_now_secs();
        if let Ok(mut samples) = self.recorded_samples.lock() {
            samples
                .entry(est.key.clone())
                .and_modify(|prev| {
                    prev.peak_bytes = prev.peak_bytes.max(peak_rss_bytes);
                    prev.succeeded |= succeeded;
                })
                .or_insert(ObservedPeak {
                    peak_bytes: peak_rss_bytes,
                    succeeded,
                });
        }
        if let Ok(mut hist) = self.history.lock() {
            match hist.get_mut(&est.key) {
                Some(entry) => {
                    entry.peak_bytes = merge_peak_rss(entry.peak_bytes, peak_rss_bytes, succeeded);
                    entry.last_seen_secs = now_secs;
                }
                None if succeeded => {
                    hist.insert(
                        est.key.clone(),
                        HistoryEntry {
                            peak_bytes: peak_rss_bytes,
                            last_seen_secs: now_secs,
                        },
                    );
                }
                None => {}
            }
        }
    }

    /// Synchronized read-modify-write flush of observed peak RSS samples to
    /// `unit-memory.tsv` under `history.lock`. Best-effort: failures are logged
    /// at debug level and never fail the build or disable admission.
    pub fn flush_history(&self) {
        if !self.memory_enabled {
            return;
        }
        let samples = match self.recorded_samples.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        if samples.is_empty() {
            return;
        }
        if let Err(e) = self.flush_history_inner(&samples) {
            debug!("failed to flush admission unit memory history: {e}");
        }
    }

    fn flush_history_inner(&self, samples: &HashMap<String, ObservedPeak>) -> io::Result<()> {
        let lock_path = self.dir.join(HISTORY_LOCK_FILE);
        let lock_file = open_lock_file(&lock_path)?;
        flock::lock_exclusive(&lock_file)?;
        let _guard = CoordinatorGuard { _file: lock_file };

        let mut merged = load_history_strict(&self.dir)?;
        let now_secs = unix_now_secs();
        for (key, observed) in samples {
            match merged.get_mut(key) {
                Some(entry) => {
                    entry.peak_bytes =
                        merge_peak_rss(entry.peak_bytes, observed.peak_bytes, observed.succeeded);
                    entry.last_seen_secs = now_secs;
                }
                None if observed.succeeded => {
                    merged.insert(
                        key.clone(),
                        HistoryEntry {
                            peak_bytes: observed.peak_bytes,
                            last_seen_secs: now_secs,
                        },
                    );
                }
                None => {}
            }
        }

        let mut rows: Vec<(String, HistoryEntry)> = merged.into_iter().collect();
        if rows.len() > MAX_HISTORY_ENTRIES {
            rows.sort_by(|a, b| b.1.last_seen_secs.cmp(&a.1.last_seen_secs));
            rows.truncate(MAX_HISTORY_ENTRIES);
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));

        let mut buf = String::with_capacity(rows.len() * 80 + 64);
        buf.push_str(HISTORY_HEADER);
        buf.push('\n');
        for (key, entry) in &rows {
            use std::fmt::Write as _;
            let _ = writeln!(buf, "{key}\t{}\t{}", entry.peak_bytes, entry.last_seen_secs);
        }

        let tmp_name = format!(
            ".{HISTORY_FILE}.{}.{}.tmp",
            std::process::id(),
            unix_now_ms()
        );
        let tmp_path = self.dir.join(tmp_name);
        {
            let mut tmp = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            tmp.write_all(buf.as_bytes())?;
            tmp.flush()?;
        }
        let target_path = self.dir.join(HISTORY_FILE);
        if let Err(e) = replace_file_atomic(&tmp_path, &target_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        if let Ok(mut hist) = self.history.lock() {
            *hist = rows.into_iter().collect();
        }
        Ok(())
    }

    fn finalize_grant_candidate(
        self: &Arc<Self>,
        candidate_pos: usize,
        slot_index: usize,
        lock_file: File,
        est: &UnitEstimate,
        now_ms: u64,
    ) -> CandidateAdmission {
        if let Err(e) = write_slot_meta(&self.dir, slot_index, est, now_ms) {
            let _ = flock::unlock(&lock_file);
            drop(lock_file);
            return self.trip_fail_open_candidate(&e);
        }
        if let Ok(mut held) = self.in_process_held_slots.lock() {
            held.insert(slot_index);
        }
        CandidateAdmission::Granted {
            candidate_pos,
            permit: AdmissionPermit {
                kind: PermitKind::Slot {
                    lock: Some(lock_file),
                    slot_index,
                    controller: Arc::clone(self),
                },
            },
        }
    }

    fn check_memory_limits(
        &self,
        probed_mem: Option<SystemMemory>,
        total_reserved: u64,
        recent_unmaterialized: u64,
        needed_bytes: u64,
    ) -> Option<WaitReason> {
        let sys_mem = probed_mem?;
        if sys_mem.total == 0 {
            return None;
        }

        // Rule 1: estimated aggregate peak budget using checked integer math.
        let budget =
            ((sys_mem.total as u128).saturating_mul(self.max_memory_percent as u128) / 100) as u64;
        if total_reserved.saturating_add(needed_bytes) > budget {
            return Some(WaitReason::MemoryBudget {
                reserved: total_reserved,
                needed: needed_bytes,
                budget,
            });
        }

        // Rule 2: live available memory floor + linearly decayed startup burst
        // guard for recently admitted peers + this job's estimate. Always
        // enforced even when `min-free-memory = "none"` and `ramp == 0` so a
        // job whose estimate exceeds all available memory still defers while
        // other jobs are running.
        let floor = self.min_free_memory.resolve(sys_mem.total);
        let required_avail = floor
            .saturating_add(recent_unmaterialized)
            .saturating_add(needed_bytes);
        if sys_mem.available < required_avail {
            return Some(WaitReason::MemoryPressure {
                available: sys_mem.available,
                needed: needed_bytes,
                floor,
            });
        }

        None
    }

    fn try_lock_coordinator(&self) -> CoordinatorLockAttempt {
        let path = self.dir.join(COORDINATOR_LOCK_FILE);
        let file = match open_lock_file(&path) {
            Ok(f) => f,
            Err(e) => return CoordinatorLockAttempt::Error(e),
        };
        match flock::try_lock_exclusive(&file) {
            Ok(()) => CoordinatorLockAttempt::Acquired(CoordinatorGuard { _file: file }),
            Err(fs::TryLockError::WouldBlock) => CoordinatorLockAttempt::Busy,
            Err(fs::TryLockError::Error(e)) => CoordinatorLockAttempt::Error(e),
        }
    }

    fn scan_slots(&self, now_ms: u64, keep_candidate: bool) -> io::Result<LiveScan> {
        // Lazily enumerate existing `slot-NNN.lock` files (up to `MAX_SLOTS`)
        // so we never create unused slot files on every scan, while still
        // observing every live slot across heterogeneous `max-jobs` configs.
        // Propagate enumeration errors so an incomplete scan can never be
        // misread as `live_slots == 0`.
        let mut existing: Vec<usize> = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            if let Some(idx) = parse_slot_lock_name(&entry.file_name()) {
                if idx < MAX_SLOTS {
                    existing.push(idx);
                }
            }
        }
        existing.sort_unstable();
        existing.dedup();

        let local_held: HashSet<usize> = match self.in_process_held_slots.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };

        let mut live_slots = 0usize;
        let mut total_reserved = 0u64;
        let mut recent_unmaterialized = 0u64;
        let mut has_unknown_live_meta = false;
        let mut candidate_slot: Option<(usize, File)> = None;
        let mut live_indices = HashSet::default();

        for idx in &existing {
            let idx = *idx;
            if local_held.contains(&idx) {
                live_slots += 1;
                live_indices.insert(idx);
                match read_live_slot_meta(&self.dir, idx, now_ms) {
                    Some((mem, age)) => {
                        total_reserved = total_reserved.saturating_add(mem);
                        recent_unmaterialized = recent_unmaterialized
                            .saturating_add(linear_decay_unmaterialized(mem, age));
                    }
                    None => has_unknown_live_meta = true,
                }
                continue;
            }

            let lock_path = slot_lock_path(&self.dir, idx);
            let file = match OpenOptions::new().read(true).write(true).open(&lock_path) {
                Ok(f) => f,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };

            match flock::try_lock_exclusive(&file) {
                Ok(()) => {
                    if keep_candidate && candidate_slot.is_none() && idx < self.max_jobs {
                        candidate_slot = Some((idx, file));
                    } else {
                        let _ = flock::unlock(&file);
                        drop(file);
                    }
                }
                Err(fs::TryLockError::WouldBlock) => {
                    live_slots += 1;
                    live_indices.insert(idx);
                    match read_live_slot_meta(&self.dir, idx, now_ms) {
                        Some((mem, age)) => {
                            total_reserved = total_reserved.saturating_add(mem);
                            recent_unmaterialized = recent_unmaterialized
                                .saturating_add(linear_decay_unmaterialized(mem, age));
                        }
                        None => has_unknown_live_meta = true,
                    }
                }
                Err(fs::TryLockError::Error(e)) => {
                    if let Some((_, cand)) = candidate_slot.take() {
                        let _ = flock::unlock(&cand);
                    }
                    return Err(e);
                }
            }
        }

        // Also account for any locally held slot whose file wasn't visible yet.
        for &idx in &local_held {
            if !live_indices.contains(&idx) {
                live_slots += 1;
                live_indices.insert(idx);
                match read_live_slot_meta(&self.dir, idx, now_ms) {
                    Some((mem, age)) => {
                        total_reserved = total_reserved.saturating_add(mem);
                        recent_unmaterialized = recent_unmaterialized
                            .saturating_add(linear_decay_unmaterialized(mem, age));
                    }
                    None => has_unknown_live_meta = true,
                }
            }
        }

        // If we haven't found an existing free slot below `self.max_jobs`,
        // lazily create the lowest unused index in `0..self.max_jobs`.
        if keep_candidate && candidate_slot.is_none() && live_slots < self.max_jobs {
            for idx in 0..self.max_jobs {
                if live_indices.contains(&idx) {
                    continue;
                }
                let lock_path = slot_lock_path(&self.dir, idx);
                let file = open_lock_file(&lock_path)?;
                match flock::try_lock_exclusive(&file) {
                    Ok(()) => {
                        candidate_slot = Some((idx, file));
                        break;
                    }
                    Err(fs::TryLockError::WouldBlock) => {
                        live_slots += 1;
                        live_indices.insert(idx);
                        match read_live_slot_meta(&self.dir, idx, now_ms) {
                            Some((mem, age)) => {
                                total_reserved = total_reserved.saturating_add(mem);
                                recent_unmaterialized = recent_unmaterialized
                                    .saturating_add(linear_decay_unmaterialized(mem, age));
                            }
                            None => has_unknown_live_meta = true,
                        }
                    }
                    Err(fs::TryLockError::Error(e)) => return Err(e),
                }
            }
        }

        Ok(LiveScan {
            live_slots,
            total_reserved,
            recent_unmaterialized,
            has_unknown_live_meta,
            candidate_slot,
        })
    }

    fn trip_fail_open_candidate(&self, err: &io::Error) -> CandidateAdmission {
        if !self.failed_open.swap(true, Ordering::AcqRel) {
            warn!(
                "cross-process admission encountered an I/O error in `{}` ({err}); \
                 failing open for the rest of this build",
                self.dir.display()
            );
        }
        CandidateAdmission::Granted {
            candidate_pos: 0,
            permit: AdmissionPermit {
                kind: PermitKind::FailOpen,
            },
        }
    }
}

/// Verifies that the filesystem at `dir` genuinely enforces exclusive locks
/// between two independent open handles of `probe.lock` without unlinking it.
fn verify_independent_handle_locking(dir: &Path) -> Result<(), String> {
    let probe_path = dir.join(PROBE_LOCK_FILE);
    let f1 = open_lock_file(&probe_path)
        .map_err(|e| format!("cannot open `{}`: {e}", probe_path.display()))?;
    for attempt in 0..5u32 {
        match flock::try_lock_exclusive(&f1) {
            Ok(()) => {
                let f2 = match open_lock_file(&probe_path) {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = flock::unlock(&f1);
                        return Err(format!("cannot reopen `{}`: {e}", probe_path.display()));
                    }
                };
                let second = flock::try_lock_exclusive(&f2);
                match second {
                    Err(fs::TryLockError::WouldBlock) => {
                        let _ = flock::unlock(&f1);
                        return Ok(());
                    }
                    Ok(()) => {
                        let _ = flock::unlock(&f2);
                        let _ = flock::unlock(&f1);
                        return Err(
                            "filesystem did not reject concurrent exclusive lock on independent handle"
                                .to_string(),
                        );
                    }
                    Err(fs::TryLockError::Error(e)) => {
                        let _ = flock::unlock(&f1);
                        return Err(format!("lock probe failed: {e}"));
                    }
                }
            }
            Err(fs::TryLockError::WouldBlock) => {
                // Another process is concurrently running the startup probe;
                // retry briefly so we still verify independent-handle exclusion
                // directly whenever possible. If contention persists, the
                // observed cross-process `WouldBlock` itself confirms active
                // exclusive lock enforcement on this volume.
                if attempt + 1 < 5 {
                    std::thread::sleep(Duration::from_millis(10 * (attempt as u64 + 1)));
                    continue;
                }
                return Ok(());
            }
            Err(fs::TryLockError::Error(e)) => {
                if flock::error_unsupported(&e) {
                    return Err(format!("file locking unsupported ({e})"));
                } else {
                    return Err(format!("failed to probe lock ({e})"));
                }
            }
        }
    }
    Ok(())
}

/// Computes a bounded, jittered backoff duration in `50ms..=350ms` for
/// admission retry polling.
pub fn jittered_retry_delay(attempt: u32) -> Duration {
    let base_ms: u64 = match attempt {
        0 => 50,
        1 => 100,
        2 => 180,
        _ => 250,
    };
    let pid = std::process::id() as u64;
    let time_mix = monotonic_or_unix_ms();
    let jitter_ms =
        (pid.wrapping_mul(31) ^ time_mix.wrapping_mul(17) ^ (attempt as u64 * 13)) % 101;
    Duration::from_millis((base_ms + jitter_ms).min(350))
}

fn open_lock_file(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
}

fn slot_lock_path(dir: &Path, idx: usize) -> PathBuf {
    dir.join(format!("slot-{idx:03}.lock"))
}

fn slot_meta_path(dir: &Path, idx: usize) -> PathBuf {
    dir.join(format!("slot-{idx:03}.meta"))
}

fn parse_slot_lock_name(name: &std::ffi::OsStr) -> Option<usize> {
    let s = name.to_str()?;
    let middle = s.strip_prefix("slot-")?.strip_suffix(".lock")?;
    if middle.is_empty() || !middle.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    middle.parse::<usize>().ok()
}

fn write_slot_meta(dir: &Path, idx: usize, est: &UnitEstimate, now_ms: u64) -> io::Result<()> {
    let path = slot_meta_path(dir, idx);
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path)?;
    // Keep metadata minimal and privacy-safe (no full workspace paths).
    let line = format!(
        "{META_VERSION} pid={} bytes={} started_ms={}\n",
        std::process::id(),
        est.estimated_bytes,
        now_ms,
    );
    file.write_all(line.as_bytes())?;
    file.flush()
}

/// Reads metadata for a LIVE (`WouldBlock`) slot under `admission.lock`.
/// Returns `None` if missing or malformed so the caller applies a conservative
/// policy instead of under-reserving.
fn read_live_slot_meta(dir: &Path, idx: usize, now_ms: u64) -> Option<(u64, Duration)> {
    let path = slot_meta_path(dir, idx);
    let mut text = String::new();
    let mut file = File::open(&path).ok()?;
    file.read_to_string(&mut text).ok()?;
    parse_slot_meta(&text, now_ms)
}

fn parse_slot_meta(text: &str, now_ms: u64) -> Option<(u64, Duration)> {
    let first_line = text.lines().next()?;
    let mut parts = first_line.split_whitespace();
    if parts.next() != Some(META_VERSION) {
        return None;
    }
    let mut bytes: Option<u64> = None;
    let mut started_ms: Option<u64> = None;
    for tok in parts {
        if let Some(v) = tok.strip_prefix("bytes=") {
            bytes = v.parse::<u64>().ok();
        } else if let Some(v) = tok.strip_prefix("started_ms=") {
            started_ms = v.parse::<u64>().ok();
        }
    }
    let bytes = bytes.filter(|&b| b > 0)?;
    let started_ms = started_ms?;
    // Tolerate clock rollback or future timestamps conservatively (age = 0 =>
    // full ramp protection).
    let age = Duration::from_millis(now_ms.saturating_sub(started_ms));
    Some((bytes, age))
}

/// Linear decay of a peer slot's unmaterialized RSS contribution over
/// [`RAMP_WINDOW`]: `age = 0 => 100%`, `age = RAMP_WINDOW/2 => 50%`,
/// `age >= RAMP_WINDOW => 0%`.
fn linear_decay_unmaterialized(reserved_bytes: u64, age: Duration) -> u64 {
    let window_ms = RAMP_WINDOW.as_millis() as u128;
    let age_ms = age.as_millis();
    if age_ms >= window_ms || window_ms == 0 {
        return 0;
    }
    let remaining_ms = window_ms - age_ms;
    ((reserved_bytes as u128).saturating_mul(remaining_ms) / window_ms) as u64
}

/// Fast upward ramp / slow downward decay for historical unit peak RSS.
/// Failed compilations can raise an estimate but never lower it.
fn merge_peak_rss(old: u64, observed: u64, succeeded: bool) -> u64 {
    if observed >= old {
        observed
    } else if !succeeded {
        old
    } else {
        old.saturating_sub((old - observed) / 8)
    }
}

fn load_history_strict(dir: &Path) -> io::Result<HashMap<String, HistoryEntry>> {
    let path = dir.join(HISTORY_FILE);
    match fs::read_to_string(&path) {
        Ok(text) => Ok(parse_history_tsv(&text)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(HashMap::default()),
        Err(e) => Err(e),
    }
}

fn load_history_best_effort(dir: &Path) -> HashMap<String, HistoryEntry> {
    load_history_strict(dir).unwrap_or_default()
}

fn parse_history_tsv(text: &str) -> HashMap<String, HistoryEntry> {
    let mut map = HashMap::default();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() != 8 {
            continue;
        }
        let Ok(peak_bytes) = cols[6].parse::<u64>() else {
            continue;
        };
        let Ok(last_seen_secs) = cols[7].parse::<u64>() else {
            continue;
        };
        if peak_bytes == 0 {
            continue;
        }
        let key = cols[0..6].join("\t");
        map.insert(
            key,
            HistoryEntry {
                peak_bytes,
                last_seen_secs,
            },
        );
    }
    map
}

fn replace_file_atomic(tmp_path: &Path, target_path: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_REPLACE_EXISTING, MoveFileExW};

        let src: Vec<u16> = tmp_path.as_os_str().encode_wide().chain(Some(0)).collect();
        let dst: Vec<u16> = target_path
            .as_os_str()
            .encode_wide()
            .chain(Some(0))
            .collect();
        // SAFETY: `src` and `dst` are valid NUL-terminated UTF-16 paths.
        // `MOVEFILE_REPLACE_EXISTING` replaces `dst` in one OS call without
        // unlinking `dst` first if replacement fails.
        if unsafe { MoveFileExW(src.as_ptr(), dst.as_ptr(), MOVEFILE_REPLACE_EXISTING) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp_path, target_path)
    }
}

fn parse_max_jobs(cfg: Option<&AdmissionMaxJobsConfig>) -> CargoResult<usize> {
    let auto = || {
        available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, MAX_SLOTS)
    };
    match cfg {
        None => Ok(auto()),
        Some(AdmissionMaxJobsConfig::Integer(j)) => {
            if *j < 1 || (*j as usize) > MAX_SLOTS {
                bail!(
                    "invalid `build.admission.max-jobs` value `{j}`: \
                     expected an integer in `1..={MAX_SLOTS}`, \"auto\", or \"default\""
                );
            }
            Ok(*j as usize)
        }
        Some(AdmissionMaxJobsConfig::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Ok(auto()),
            _ => bail!(
                "invalid `build.admission.max-jobs` value `{s}`: \
                 expected an integer in `1..={MAX_SLOTS}`, \"auto\", or \"default\""
            ),
        },
    }
}

fn parse_min_free_memory(cfg: Option<&str>) -> CargoResult<MinFreeMemory> {
    match cfg.map(str::trim) {
        None | Some("auto") => Ok(MinFreeMemory::Auto),
        Some(s) if s.eq_ignore_ascii_case("none") || s == "0" => Ok(MinFreeMemory::Disabled),
        Some(s) => {
            let bytes = parse_checked_memory_size("build.admission.min-free-memory", s, true)?;
            if bytes == 0 {
                Ok(MinFreeMemory::Disabled)
            } else {
                Ok(MinFreeMemory::Bytes(bytes))
            }
        }
    }
}

fn parse_max_memory_percent(cfg: Option<u32>) -> CargoResult<u32> {
    let pct = cfg.unwrap_or(DEFAULT_MAX_MEMORY_PERCENT);
    if pct == 0 || pct > 100 {
        bail!(
            "invalid `build.admission.max-memory-percent` value `{pct}`: \
             expected an integer in `1..=100`"
        );
    }
    Ok(pct)
}

fn parse_default_unit_memory(cfg: Option<&str>) -> CargoResult<u64> {
    match cfg.map(str::trim) {
        None => Ok(DEFAULT_UNIT_MEMORY_BYTES),
        Some(s) => parse_checked_memory_size("build.admission.default-unit-memory", s, false),
    }
}

fn parse_package_memory(cfg: Option<&BuildAdmissionConfig>) -> CargoResult<HashMap<String, u64>> {
    let mut out = HashMap::default();
    let Some(pkgs) = cfg.and_then(|c| c.package.as_ref()) else {
        return Ok(out);
    };
    for (pkg, pkg_cfg) in pkgs {
        if let Some(raw) = pkg_cfg.memory.as_deref() {
            let key = format!("build.admission.package.{pkg}.memory");
            let bytes = parse_checked_memory_size(&key, raw.trim(), false)?;
            out.insert(pkg.clone(), bytes);
        }
    }
    Ok(out)
}

/// Parses a memory size using strict checked integer arithmetic (decimal
/// `B`/`kB`/`MB`/`GB` or binary `kiB`/`MiB`/`GiB`, optional single fractional
/// digit when a unit suffix is present), rejecting overflows above `u64::MAX`.
fn parse_checked_memory_size(key: &str, raw: &str, allow_zero: bool) -> CargoResult<u64> {
    let s = raw.trim();
    if s.is_empty() {
        bail!("invalid `{key}` value `{raw}`: expected a memory size");
    }

    let num_end = s
        .bytes()
        .take_while(|b| b.is_ascii_digit() || *b == b'.')
        .count();
    let (num_part, suffix_part) = s.split_at(num_end);
    let suffix = suffix_part.trim();

    if num_part.is_empty() {
        bail!(
            "invalid `{key}` value `{raw}`: \
             expected a number with an optional B, kB, MB, GB, kiB, MiB, or GiB suffix"
        );
    }

    let factor: u128 = match suffix.to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "kb" => 1_000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "kib" => 1024,
        "mib" => 1024 * 1024,
        "gib" => 1024 * 1024 * 1024,
        _ => bail!(
            "invalid `{key}` value `{raw}`: \
             expected a number with an optional B, kB, MB, GB, kiB, MiB, or GiB suffix"
        ),
    };

    let total: u128 = if let Some((whole_str, frac_str)) = num_part.split_once('.') {
        if suffix.is_empty()
            || whole_str.is_empty()
            || frac_str.len() != 1
            || !whole_str.bytes().all(|b| b.is_ascii_digit())
            || !frac_str.bytes().all(|b| b.is_ascii_digit())
        {
            bail!(
                "invalid `{key}` value `{raw}`: \
                 expected a number with an optional single decimal digit and unit suffix"
            );
        }
        let whole = whole_str
            .parse::<u128>()
            .map_err(|_| anyhow::anyhow!("invalid `{key}` value `{raw}`: size overflows u64"))?;
        let tenths = (frac_str.as_bytes()[0] - b'0') as u128;
        let whole_bytes = whole
            .checked_mul(factor)
            .ok_or_else(|| anyhow::anyhow!("invalid `{key}` value `{raw}`: size overflows u64"))?;
        let frac_bytes = factor
            .checked_mul(tenths)
            .map(|v| v / 10)
            .ok_or_else(|| anyhow::anyhow!("invalid `{key}` value `{raw}`: size overflows u64"))?;
        whole_bytes
            .checked_add(frac_bytes)
            .ok_or_else(|| anyhow::anyhow!("invalid `{key}` value `{raw}`: size overflows u64"))?
    } else {
        if !num_part.bytes().all(|b| b.is_ascii_digit()) {
            bail!(
                "invalid `{key}` value `{raw}`: \
                 expected a non-negative number with an optional B, kB, MB, GB, kiB, MiB, or GiB suffix"
            );
        }
        let whole = num_part
            .parse::<u128>()
            .map_err(|_| anyhow::anyhow!("invalid `{key}` value `{raw}`: size overflows u64"))?;
        whole
            .checked_mul(factor)
            .ok_or_else(|| anyhow::anyhow!("invalid `{key}` value `{raw}`: size overflows u64"))?
    };

    let bytes = u64::try_from(total)
        .map_err(|_| anyhow::anyhow!("invalid `{key}` value `{raw}`: size overflows u64"))?;
    if !allow_zero && bytes == 0 {
        bail!("invalid `{key}` value `{raw}`: expected a positive memory size");
    }
    Ok(bytes)
}

fn default_estimate_for_mode(base: u64, mode: CompileMode, is_local: bool) -> u64 {
    let scaled = match (mode, is_local) {
        (CompileMode::RunCustomBuild, _) => base / 4,
        (CompileMode::Check { .. }, true) => base,
        (CompileMode::Check { .. }, false) => base / 2,
        (_, true) => base.saturating_mul(2),
        (_, false) => base,
    };
    scaled.max(MIN_UNIT_MEMORY_BYTES)
}

fn target_kind_bucket(kind: &TargetKind) -> &'static str {
    match kind {
        TargetKind::Lib(_) => "lib",
        TargetKind::Bin => "bin",
        TargetKind::Test => "test",
        TargetKind::Bench => "bench",
        TargetKind::ExampleLib(_) => "example-lib",
        TargetKind::ExampleBin => "example-bin",
        TargetKind::CustomBuild => "build-script",
    }
}

fn compile_mode_bucket(mode: CompileMode) -> &'static str {
    match mode {
        CompileMode::Test => "test",
        CompileMode::Build => "build",
        CompileMode::Check { test: true } => "check-test",
        CompileMode::Check { test: false } => "check",
        CompileMode::Doc { .. } => "doc",
        CompileMode::Doctest => "doctest",
        CompileMode::Docscrape => "docscrape",
        CompileMode::RunCustomBuild => "run-build-script",
    }
}

fn sanitize_field(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_whitespace() || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect()
}

/// Shared cross-process timestamp in milliseconds. Uses Linux `CLOCK_BOOTTIME`
/// (monotonic across processes, immune to wall-clock adjustments) where
/// available, falling back to `SystemTime` on other platforms.
fn monotonic_or_unix_ms() -> u64 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: zero-initializing `libc::timespec` is valid across all Linux
        // ABIs including 32-bit/time64 targets with padding fields.
        let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
        // SAFETY: `ts` is a valid writable `timespec`.
        let r = unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut ts) };
        if r == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0 {
            let secs_ms = (ts.tv_sec as u64).saturating_mul(1000);
            let nsec_ms = (ts.tv_nsec as u64) / 1_000_000;
            return secs_ms.saturating_add(nsec_ms);
        }
    }
    unix_now_ms()
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Platform OS / cgroup memory telemetry
// ---------------------------------------------------------------------------

fn probe_system_memory() -> Option<SystemMemory> {
    imp::probe_system_memory()
}

#[cfg(target_os = "linux")]
mod imp {
    use super::SystemMemory;
    use std::fs;
    use std::path::{Path, PathBuf};

    pub(super) fn probe_system_memory() -> Option<SystemMemory> {
        let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
        let host = parse_proc_meminfo(&meminfo)?;

        let mut effective_total = host.total;
        let mut effective_avail = host.available;

        if let Some(cg) = probe_cgroup_v2_memory() {
            effective_total = effective_total.min(cg.total);
            effective_avail = effective_avail.min(cg.available);
        }

        Some(SystemMemory {
            total: effective_total,
            available: effective_avail.min(effective_total),
        })
    }

    pub(super) fn parse_proc_meminfo(content: &str) -> Option<SystemMemory> {
        let mut total_kib: Option<u64> = None;
        let mut avail_kib: Option<u64> = None;
        let mut free_kib: Option<u64> = None;
        let mut cached_kib: Option<u64> = None;
        let mut buffers_kib: Option<u64> = None;

        for line in content.lines() {
            let Some((key, rest)) = line.split_once(':') else {
                continue;
            };
            let val = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
            let Some(kib) = val else {
                continue;
            };
            match key {
                "MemTotal" => total_kib = Some(kib),
                "MemAvailable" => avail_kib = Some(kib),
                "MemFree" => free_kib = Some(kib),
                "Cached" => cached_kib = Some(kib),
                "Buffers" => buffers_kib = Some(kib),
                _ => {}
            }
        }

        let total = total_kib?.saturating_mul(1024);
        let avail = match avail_kib {
            Some(a) => a.saturating_mul(1024),
            None => free_kib?
                .saturating_add(buffers_kib.unwrap_or(0))
                .saturating_add(cached_kib.unwrap_or(0))
                .saturating_mul(1024),
        };
        if total == 0 {
            return None;
        }
        Some(SystemMemory {
            total,
            available: avail.min(total),
        })
    }

    fn probe_cgroup_v2_memory() -> Option<SystemMemory> {
        let mountinfo = fs::read("/proc/self/mountinfo").ok();
        let cgroup_file = fs::read("/proc/self/cgroup").ok()?;
        let proc_path = parse_cgroup_v2_path(&cgroup_file)?;
        let mounts = mountinfo
            .as_deref()
            .map(|mi| resolve_cgroup2_mounts(mi, &proc_path))
            .unwrap_or_default();
        if mounts.is_empty() {
            return probe_cgroup_v2_ancestors(Path::new("/sys/fs/cgroup"), &proc_path);
        }
        probe_cgroup_v2_all_mounts(&mounts)
    }

    /// Resolves ALL matching `cgroup2` mounts from `/proc/self/mountinfo` for
    /// `proc_cgroup_path`, taking BOTH field 4 (`root` within the cgroup
    /// hierarchy) and field 5 (`mountpoint`) into account as raw path bytes
    /// (so unrelated or cgroup non-UTF-8 mount paths never abort parsing).
    ///
    /// Returning every matching mount (rather than only the single most
    /// specific subtree mount) ensures stricter limits on higher ancestors
    /// visible through a `/` mount are never missed.
    pub(super) fn resolve_cgroup2_mounts(
        mountinfo: &[u8],
        proc_cgroup_path: &[u8],
    ) -> Vec<(PathBuf, Vec<u8>)> {
        let norm_proc = normalize_cgroup_path_bytes(proc_cgroup_path);
        let mut mounts: Vec<(PathBuf, Vec<u8>)> = Vec::new();

        for raw_line in mountinfo.split(|&b| b == b'\n') {
            let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
            if line.is_empty() {
                continue;
            }
            let fields: Vec<&[u8]> = line
                .split(|&b| b == b' ' || b == b'\t')
                .filter(|f| !f.is_empty())
                .collect();
            let Some(sep) = fields.iter().position(|&f| f == b"-") else {
                continue;
            };
            if sep < 5 || fields.get(sep + 1).copied() != Some(b"cgroup2".as_slice()) {
                continue;
            }
            // mountinfo fields before `-`: 0=id 1=parent 2=major:minor 3=root 4=mountpoint
            let root_bytes = unescape_mount_bytes(fields[3]);
            let norm_root = normalize_cgroup_path_bytes(&root_bytes);

            let rel = if norm_root.as_slice() == b"/" {
                norm_proc.clone()
            } else if norm_proc == norm_root {
                vec![b'/']
            } else if let Some(rest) = norm_proc.strip_prefix(norm_root.as_slice()) {
                if rest.first() == Some(&b'/') {
                    rest.to_vec()
                } else {
                    continue;
                }
            } else {
                continue;
            };

            let mount_point = path_from_mount_bytes(unescape_mount_bytes(fields[4]));
            let entry = (mount_point, rel);
            if !mounts.contains(&entry) {
                mounts.push(entry);
            }
        }

        mounts
    }

    fn normalize_cgroup_path_bytes(mut p: &[u8]) -> Vec<u8> {
        while p.last() == Some(&b'/') {
            p = &p[..p.len() - 1];
        }
        if p.is_empty() {
            vec![b'/']
        } else if p[0] == b'/' {
            p.to_vec()
        } else {
            let mut out = Vec::with_capacity(p.len() + 1);
            out.push(b'/');
            out.extend_from_slice(p);
            out
        }
    }

    /// Decodes `/proc/self/mountinfo` octal escapes (`\040`, etc.) into raw
    /// path bytes, preserving arbitrary multi-byte UTF-8 and non-UTF-8 bytes.
    pub(super) fn unescape_mount_bytes(bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\\' && i + 3 < bytes.len() {
                if let Ok(s) = std::str::from_utf8(&bytes[i + 1..i + 4]) {
                    if let Ok(val) = u8::from_str_radix(s, 8) {
                        out.push(val);
                        i += 4;
                        continue;
                    }
                }
            }
            out.push(bytes[i]);
            i += 1;
        }
        out
    }

    fn path_from_mount_bytes(bytes: Vec<u8>) -> PathBuf {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        PathBuf::from(OsString::from_vec(bytes))
    }

    pub(super) fn parse_cgroup_v2_path(cgroup_content: &[u8]) -> Option<Vec<u8>> {
        for raw_line in cgroup_content.split(|&b| b == b'\n') {
            let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
            if let Some(rest) = line.strip_prefix(b"0::") {
                return Some(normalize_cgroup_path_bytes(rest));
            }
        }
        None
    }

    /// Aggregates the strictest `(total, available)` memory bounds across all
    /// accessible matching `cgroup2` mounts.
    pub(super) fn probe_cgroup_v2_all_mounts(
        mounts: &[(PathBuf, Vec<u8>)],
    ) -> Option<SystemMemory> {
        let mut best_total: Option<u64> = None;
        let mut best_avail: Option<u64> = None;
        for (mount_point, rel) in mounts {
            if let Some(mem) = probe_cgroup_v2_ancestors(mount_point, rel) {
                best_total = Some(best_total.map_or(mem.total, |b| b.min(mem.total)));
                best_avail = Some(best_avail.map_or(mem.available, |b| b.min(mem.available)));
            }
        }
        Some(SystemMemory {
            total: best_total?,
            available: best_avail?,
        })
    }

    /// Walks from `<mount_root>/<rel_path>` up to `<mount_root>`, computing
    /// `(total, available)` independently at each ancestor with a finite
    /// `memory.max` and returning the minimum across ancestors.
    pub(super) fn probe_cgroup_v2_ancestors(
        mount_root: &Path,
        rel_path: &[u8],
    ) -> Option<SystemMemory> {
        let mut trimmed = rel_path;
        while trimmed.first() == Some(&b'/') {
            trimmed = &trimmed[1..];
        }
        let mut cur = if trimmed.is_empty() {
            mount_root.to_path_buf()
        } else {
            mount_root.join(path_from_mount_bytes(trimmed.to_vec()))
        };

        let mut best_total: Option<u64> = None;
        let mut best_avail: Option<u64> = None;

        loop {
            if let Some(mem) = read_cgroup_v2_dir(&cur) {
                best_total = Some(best_total.map_or(mem.total, |b| b.min(mem.total)));
                best_avail = Some(best_avail.map_or(mem.available, |b| b.min(mem.available)));
            }
            if cur == mount_root {
                break;
            }
            let Some(parent) = cur.parent() else {
                break;
            };
            if !parent.starts_with(mount_root) {
                break;
            }
            cur = parent.to_path_buf();
        }

        Some(SystemMemory {
            total: best_total?,
            available: best_avail?,
        })
    }

    fn read_cgroup_v2_dir(dir: &Path) -> Option<SystemMemory> {
        let max_str = fs::read_to_string(dir.join("memory.max")).ok()?;
        let max_trimmed = max_str.trim();
        if max_trimmed == "max" {
            return None;
        }
        let max_bytes = max_trimmed.parse::<u64>().ok()?;
        if max_bytes == 0 {
            return None;
        }
        let cur_bytes = fs::read_to_string(dir.join("memory.current"))
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?;

        // Conservatively credit only 50% of `inactive_file` (capped at
        // `cur_bytes`) as reclaimable page cache inside this cgroup.
        let inactive_file = fs::read_to_string(dir.join("memory.stat"))
            .ok()
            .and_then(|s| parse_cgroup_stat_key(&s, "inactive_file"))
            .unwrap_or(0)
            .min(cur_bytes);
        let reclaim_credit = inactive_file / 2;

        let working_set = cur_bytes.saturating_sub(reclaim_credit);
        let avail = max_bytes.saturating_sub(working_set);
        Some(SystemMemory {
            total: max_bytes,
            available: avail.min(max_bytes),
        })
    }

    fn parse_cgroup_stat_key(stat: &str, wanted: &str) -> Option<u64> {
        for line in stat.lines() {
            let mut parts = line.split_whitespace();
            if parts.next() == Some(wanted) {
                return parts.next().and_then(|v| v.parse::<u64>().ok());
            }
        }
        None
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::SystemMemory;
    use std::ffi::CStr;
    use std::mem;

    // As in util::cpu, use the system Mach ABI directly. libc does not
    // expose host_page_size and deprecates its mach_host_self declaration.
    unsafe extern "C" {
        static mach_task_self_: libc::mach_port_t;
        fn mach_host_self() -> libc::mach_port_t;
        fn host_page_size(host: libc::host_t, size: *mut libc::vm_size_t) -> libc::kern_return_t;
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
    }

    pub(super) fn probe_system_memory() -> Option<SystemMemory> {
        let mut total: u64 = 0;
        let mut size = mem::size_of::<u64>();
        let name = CStr::from_bytes_with_nul(b"hw.memsize\0").ok()?;
        // SAFETY: `name` is NUL-terminated; `total` and `size` match `u64`.
        let r = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut total as *mut u64).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if r != 0 || total == 0 {
            return None;
        }

        // SAFETY: standard Mach host_statistics64 query with correctly sized
        // `vm_statistics64` buffer. Conservatively credit free pages plus half
        // of inactive pages.
        unsafe {
            let host = mach_host_self();
            let mut page_size: libc::vm_size_t = 0;
            if host_page_size(host, &mut page_size) != libc::KERN_SUCCESS || page_size == 0 {
                let _ = mach_port_deallocate(mach_task_self_, host);
                return None;
            }
            let mut vm_stat: libc::vm_statistics64 = mem::zeroed();
            let mut count = (mem::size_of::<libc::vm_statistics64>()
                / mem::size_of::<libc::integer_t>())
                as libc::mach_msg_type_number_t;
            let kr = libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                (&mut vm_stat as *mut libc::vm_statistics64).cast(),
                &mut count,
            );
            // Each mach_host_self call acquires a send right. Admission polls
            // repeatedly, so release it even if the statistics query fails.
            let _ = mach_port_deallocate(mach_task_self_, host);
            if kr != libc::KERN_SUCCESS {
                return None;
            }
            let avail_pages =
                (vm_stat.free_count as u64).saturating_add((vm_stat.inactive_count as u64) / 2);
            let available = avail_pages.saturating_mul(page_size as u64).min(total);
            Some(SystemMemory { total, available })
        }
    }

    #[test]
    fn macos_memory_probe_returns_host_memory() {
        let memory = probe_system_memory().expect("Mach host memory query must succeed");
        assert!(memory.total > 0);
        assert!(memory.available <= memory.total);
    }
}

#[cfg(windows)]
mod imp {
    use super::SystemMemory;
    use std::mem;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    pub(super) fn probe_system_memory() -> Option<SystemMemory> {
        // SAFETY: `dwLength` is initialized to the exact struct size as
        // required by `GlobalMemoryStatusEx`.
        unsafe {
            let mut status: MEMORYSTATUSEX = mem::zeroed();
            status.dwLength = mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut status) == 0 || status.ullTotalPhys == 0 {
                return None;
            }
            Some(SystemMemory {
                total: status.ullTotalPhys,
                available: status.ullAvailPhys.min(status.ullTotalPhys),
            })
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod imp {
    use super::SystemMemory;

    pub(super) fn probe_system_memory() -> Option<SystemMemory> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_est(name: &str, bytes: u64) -> UnitEstimate {
        UnitEstimate {
            key: format!("{name}\tlib\t{name}\tbuild\tdev\tx86_64-unknown-linux-gnu"),
            estimated_bytes: bytes,
            label: format!("{name}({name}:build)"),
        }
    }

    fn make_controller(
        dir: &Path,
        max_jobs: usize,
        min_free: MinFreeMemory,
        max_percent: u32,
        default_mem: u64,
        is_nested: bool,
        mem: Option<SystemMemory>,
    ) -> Arc<AdmissionController> {
        let probe: MemoryProbe = Arc::new(move || mem);
        AdmissionController::init_with_probe(
            dir.to_path_buf(),
            max_jobs,
            min_free,
            max_percent,
            default_mem,
            HashMap::default(),
            is_nested,
            mem.is_some(),
            probe,
        )
        .unwrap()
        .unwrap()
    }

    #[test]
    fn cpu_slots_enforced_across_controllers_and_recovered_on_drop() {
        let td = tempfile::tempdir().unwrap();
        let c1 = make_controller(
            td.path(),
            2,
            MinFreeMemory::Disabled,
            100,
            256 * 1024 * 1024,
            false,
            None,
        );
        let c2 = make_controller(
            td.path(),
            2,
            MinFreeMemory::Disabled,
            100,
            256 * 1024 * 1024,
            false,
            None,
        );
        let est = test_est("a", 256 * 1024 * 1024);

        let p1 = match c1.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            AdmissionDecision::Deferred(r) => panic!("expected grant, got {r}"),
        };
        let p2 = match c2.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            AdmissionDecision::Deferred(r) => panic!("expected grant, got {r}"),
        };
        assert!(matches!(
            c2.try_acquire(&est),
            AdmissionDecision::Deferred(WaitReason::CpuSlots { live: 2, max: 2 })
        ));
        assert!(c2.capacity_hint(std::slice::from_ref(&est)).is_some());

        drop(p1);
        assert!(c2.capacity_hint(std::slice::from_ref(&est)).is_none());
        let p3 = match c2.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            AdmissionDecision::Deferred(r) => panic!("expected grant after release, got {r}"),
        };
        drop(p2);
        drop(p3);
    }

    #[test]
    fn heterogeneous_max_jobs_counts_all_live_slots() {
        let td = tempfile::tempdir().unwrap();
        let big = make_controller(
            td.path(),
            4,
            MinFreeMemory::Disabled,
            100,
            256 * 1024 * 1024,
            false,
            None,
        );
        let small = make_controller(
            td.path(),
            1,
            MinFreeMemory::Disabled,
            100,
            256 * 1024 * 1024,
            false,
            None,
        );
        let est = test_est("k", 256 * 1024 * 1024);

        let p0 = match big.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            _ => panic!("expected slot 0"),
        };
        let _p1 = match big.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            _ => panic!("expected slot 1"),
        };
        drop(p0);

        // Slot 0 is free, but global live_slots == 1 >= small.max_jobs (1).
        assert!(matches!(
            small.try_acquire(&est),
            AdmissionDecision::Deferred(WaitReason::CpuSlots { live: 1, max: 1 })
        ));
    }

    #[test]
    fn memory_reservation_cap_live_pressure_and_single_scan_bypass() {
        let td = tempfile::tempdir().unwrap();
        let gib = 1024 * 1024 * 1024;
        // Total 10 GiB, max 80% => 8 GiB budget; avail 5 GiB, floor 2 GiB =>
        // 3 GiB available above floor.
        let c = make_controller(
            td.path(),
            4,
            MinFreeMemory::Bytes(2 * gib),
            80,
            gib,
            false,
            Some(SystemMemory {
                total: 10 * gib,
                available: 5 * gib,
            }),
        );
        let huge = test_est("game", 6 * gib);
        let medium = test_est("identity", 3 * gib);
        let small = test_est("wire", gib);

        // Global idle forward progress admits 1 huge job even under pressure.
        let p_huge = match c.try_acquire(&huge) {
            AdmissionDecision::Granted(p) => p,
            AdmissionDecision::Deferred(r) => panic!("global idle should admit huge: {r}"),
        };

        assert!(matches!(
            c.try_acquire(&medium),
            AdmissionDecision::Deferred(WaitReason::MemoryBudget { .. })
        ));
        assert!(matches!(
            c.try_acquire(&small),
            AdmissionDecision::Deferred(WaitReason::MemoryPressure { .. })
        ));

        drop(p_huge);

        // Single-scan multi-candidate: `huge` (6 GiB) doesn't fit when a 1 GiB
        // job is already running, so `small` (candidate_pos 1) can be admitted!
        let _p_small1 = match c.try_acquire(&small) {
            AdmissionDecision::Granted(p) => p,
            _ => panic!("expected small1"),
        };
        let candidates = [huge.clone(), small.clone()];
        match c.try_acquire_any(&candidates) {
            CandidateAdmission::Granted { candidate_pos, .. } => assert_eq!(candidate_pos, 1),
            CandidateAdmission::Deferred(r) => panic!("expected smaller candidate, got {r}"),
        }
    }

    #[test]
    fn corrupt_live_meta_defers_memory_admissions_conservatively() {
        let td = tempfile::tempdir().unwrap();
        let gib = 1024 * 1024 * 1024;
        let c = make_controller(
            td.path(),
            4,
            MinFreeMemory::Disabled,
            90,
            512 * 1024 * 1024,
            false,
            Some(SystemMemory {
                total: 10 * gib,
                available: 10 * gib,
            }),
        );
        let est = test_est("small", 256 * 1024 * 1024);
        let _p1 = match c.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            _ => panic!("expected grant"),
        };

        // Corrupt slot-000.meta while slot-000.lock is LIVE.
        fs::write(slot_meta_path(td.path(), 0), "garbage corrupted bytes").unwrap();

        assert!(matches!(
            c.try_acquire(&est),
            AdmissionDecision::Deferred(WaitReason::UnknownLiveReservation)
        ));
    }

    #[test]
    fn nested_bypass_gives_single_entitlement_and_reclaims_on_release() {
        let td = tempfile::tempdir().unwrap();
        let parent = make_controller(
            td.path(),
            1,
            MinFreeMemory::Disabled,
            100,
            256 * 1024 * 1024,
            false,
            None,
        );
        let nested = make_controller(
            td.path(),
            1,
            MinFreeMemory::Disabled,
            100,
            256 * 1024 * 1024,
            true,
            None,
        );
        let est = test_est("dep", 256 * 1024 * 1024);

        let _parent_permit = match parent.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            _ => panic!("parent should acquire slot 0"),
        };

        let n1 = match nested.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            AdmissionDecision::Deferred(r) => panic!("nested 1st job must bypass: {r}"),
        };
        assert!(matches!(
            nested.try_acquire(&est),
            AdmissionDecision::Deferred(WaitReason::CpuSlots { live: 1, max: 1 })
        ));

        drop(n1);
        let _n1_retry = match nested.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            AdmissionDecision::Deferred(r) => panic!("nested retry should regain bypass: {r}"),
        };
    }

    #[test]
    fn linear_decay_has_no_cliff() {
        let full = 1000;
        assert_eq!(linear_decay_unmaterialized(full, Duration::ZERO), 1000);
        assert_eq!(
            linear_decay_unmaterialized(full, Duration::from_secs(5)),
            500
        );
        assert_eq!(
            linear_decay_unmaterialized(full, Duration::from_secs(10)),
            0
        );
        assert_eq!(
            linear_decay_unmaterialized(full, Duration::from_secs(30)),
            0
        );
    }

    #[test]
    fn history_flush_rmw_merge_and_failed_build_never_shrinks() {
        let td = tempfile::tempdir().unwrap();
        let gib = 1024 * 1024 * 1024;
        let c1 = make_controller(
            td.path(),
            2,
            MinFreeMemory::Disabled,
            100,
            512 * 1024 * 1024,
            false,
            Some(SystemMemory {
                total: 16 * gib,
                available: 16 * gib,
            }),
        );
        let c2 = make_controller(
            td.path(),
            2,
            MinFreeMemory::Disabled,
            100,
            512 * 1024 * 1024,
            false,
            Some(SystemMemory {
                total: 16 * gib,
                available: 16 * gib,
            }),
        );

        let ea = test_est("alpha", 512 * 1024 * 1024);
        let eb = test_est("beta", 512 * 1024 * 1024);
        c1.observe_peak(&ea, 4 * gib, true);
        c1.flush_history();

        // A failed quick build of `alpha` with small RSS must NOT shrink 4 GiB,
        // while `beta` succeeds and merges cleanly without losing `alpha`.
        c2.observe_peak(&ea, 200 * 1024 * 1024, false);
        c2.observe_peak(&eb, 3 * gib, true);
        c2.flush_history();

        let reloaded = load_history_best_effort(td.path());
        assert_eq!(reloaded.get(&ea.key).map(|e| e.peak_bytes), Some(4 * gib));
        assert_eq!(reloaded.get(&eb.key).map(|e| e.peak_bytes), Some(3 * gib));
    }

    #[test]
    fn auto_min_free_memory_scales_for_small_containers() {
        let mib = 1024 * 1024;
        let gib = 1024 * mib;
        // 512 MiB container => capped at 25% = 128 MiB (not 256 MiB or 1 GiB).
        assert_eq!(MinFreeMemory::Auto.resolve(512 * mib), 128 * mib);
        // 29 GiB host => 10% = 2.9 GiB.
        assert_eq!(MinFreeMemory::Auto.resolve(29 * gib), (29 * gib) / 10);
        // 128 GiB host => clamped to 4 GiB.
        assert_eq!(MinFreeMemory::Auto.resolve(128 * gib), 4 * gib);
    }

    #[test]
    fn config_validation_rejects_invalid_bounds() {
        assert!(parse_max_jobs(Some(&AdmissionMaxJobsConfig::Integer(0))).is_err());
        assert!(parse_max_jobs(Some(&AdmissionMaxJobsConfig::Integer(-1))).is_err());
        assert!(
            parse_max_jobs(Some(&AdmissionMaxJobsConfig::Integer(
                (MAX_SLOTS + 1) as i32
            )))
            .is_err()
        );
        assert!(parse_max_jobs(Some(&AdmissionMaxJobsConfig::String("4".to_string()))).is_err());
        assert_eq!(
            parse_max_jobs(Some(&AdmissionMaxJobsConfig::Integer(1))).unwrap(),
            1
        );
        assert_eq!(
            parse_max_jobs(Some(&AdmissionMaxJobsConfig::Integer(MAX_SLOTS as i32))).unwrap(),
            MAX_SLOTS
        );
        assert!(parse_max_jobs(Some(&AdmissionMaxJobsConfig::String("auto".to_string()))).is_ok());
        assert!(
            parse_max_jobs(Some(&AdmissionMaxJobsConfig::String("default".to_string()))).is_ok()
        );
        assert!(parse_max_memory_percent(Some(0)).is_err());
        assert!(parse_max_memory_percent(Some(101)).is_err());
        assert_eq!(parse_max_memory_percent(Some(100)).unwrap(), 100);
        assert_eq!(parse_max_memory_percent(Some(85)).unwrap(), 85);
        assert!(parse_default_unit_memory(Some("0")).is_err());
        assert!(parse_default_unit_memory(Some("18446744073709551616 GiB")).is_err());
        assert!(parse_min_free_memory(Some("99999999999999999999 GiB")).is_err());
        assert_eq!(
            parse_default_unit_memory(Some("1.5 GiB")).unwrap(),
            1024 * 1024 * 1024 + 512 * 1024 * 1024
        );
        assert_eq!(
            parse_min_free_memory(Some("none")).unwrap(),
            MinFreeMemory::Disabled
        );
        assert_eq!(
            parse_min_free_memory(Some("2 GiB")).unwrap(),
            MinFreeMemory::Bytes(2 * 1024 * 1024 * 1024)
        );
    }

    #[test]
    fn live_pressure_still_enforced_when_floor_disabled_and_ramp_expired() {
        let td = tempfile::tempdir().unwrap();
        let gib = 1024 * 1024 * 1024;
        // Total 10 GiB, available only 1 GiB, min_free = Disabled, max = 100%.
        let c = make_controller(
            td.path(),
            4,
            MinFreeMemory::Disabled,
            100,
            gib,
            false,
            Some(SystemMemory {
                total: 10 * gib,
                available: gib,
            }),
        );
        let first = test_est("a", gib);
        let big = test_est("b", 2 * gib);
        let _p1 = match c.try_acquire(&first) {
            AdmissionDecision::Granted(p) => p,
            _ => panic!("global idle must admit first"),
        };
        // Backdate slot 0 so its ramp has completely expired (`age >= 10s`).
        fs::write(
            slot_meta_path(td.path(), 0),
            format!("v1 pid=1 bytes={gib} started_ms=0\n"),
        )
        .unwrap();
        // `big` needs 2 GiB > 1 GiB available; must still defer even with
        // floor == 0 and ramp == 0.
        assert!(matches!(
            c.try_acquire(&big),
            AdmissionDecision::Deferred(WaitReason::MemoryPressure { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn history_flush_aborts_on_unreadable_file_without_clobbering() {
        use std::os::unix::fs::PermissionsExt;

        let td = tempfile::tempdir().unwrap();
        let gib = 1024 * 1024 * 1024;
        let c = make_controller(
            td.path(),
            2,
            MinFreeMemory::Disabled,
            100,
            512 * 1024 * 1024,
            false,
            Some(SystemMemory {
                total: 16 * gib,
                available: 16 * gib,
            }),
        );
        let ea = test_est("alpha", 512 * 1024 * 1024);
        let eb = test_est("beta", 512 * 1024 * 1024);
        c.observe_peak(&ea, 4 * gib, true);
        c.flush_history();

        // Make `unit-memory.tsv` unreadable (simulating a transient read error)
        // unless running as root (UID 0 bypasses DAC read bits).
        if unsafe { libc::geteuid() } != 0 {
            let hist_path = td.path().join(HISTORY_FILE);
            fs::set_permissions(&hist_path, fs::Permissions::from_mode(0o000)).unwrap();
            c.observe_peak(&eb, 2 * gib, true);
            c.flush_history();
            fs::set_permissions(&hist_path, fs::Permissions::from_mode(0o644)).unwrap();

            let reloaded = load_history_strict(td.path()).unwrap();
            assert_eq!(reloaded.get(&ea.key).map(|e| e.peak_bytes), Some(4 * gib));
            assert!(!reloaded.contains_key(&eb.key));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_meminfo_and_cgroup_v2_ancestor_parsing() {
        let meminfo = "\
MemTotal:       32768000 kB
MemFree:         1000000 kB
MemAvailable:   20480000 kB
Buffers:          500000 kB
Cached:          8000000 kB
";
        let host = imp::parse_proc_meminfo(meminfo).unwrap();
        assert_eq!(host.total, 32768000 * 1024);
        assert_eq!(host.available, 20480000 * 1024);

        // Include a non-UTF-8 unrelated mount line AND a non-UTF-8 cgroup2
        // subtree mountpoint alongside the root `/` mount so raw-byte parsing
        // and multi-mount aggregation are both verified.
        let mut mountinfo = Vec::new();
        mountinfo.extend_from_slice(b"20 1 0:19 / /mnt/nonutf8_\xff_ext4 rw - ext4 /dev/sda1 rw\n");
        mountinfo.extend_from_slice(
            b"28 24 0:25 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:4 - cgroup2 cgroup2 rw,nsdelegate\n",
        );
        mountinfo.extend_from_slice("29 24 0:25 /user.slice /mnt/容器\\040cg".as_bytes());
        mountinfo.extend_from_slice(b"_\xfe rw,nosuid - cgroup2 cgroup2 rw\n");

        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let mut expected_subtree_mount = "/mnt/容器 cg_".as_bytes().to_vec();
        expected_subtree_mount.push(0xfe);
        let expected_subtree_path = PathBuf::from(OsString::from_vec(expected_subtree_mount));

        // Both `/` and the `/user.slice` subtree mount match `/user.slice/cargo.scope`.
        assert_eq!(
            imp::resolve_cgroup2_mounts(&mountinfo, b"/user.slice/cargo.scope"),
            vec![
                (
                    PathBuf::from("/sys/fs/cgroup"),
                    b"/user.slice/cargo.scope".to_vec()
                ),
                (expected_subtree_path, b"/cargo.scope".to_vec()),
            ]
        );
        assert_eq!(
            imp::resolve_cgroup2_mounts(&mountinfo, b"/system.slice/foo.service"),
            vec![(
                PathBuf::from("/sys/fs/cgroup"),
                b"/system.slice/foo.service".to_vec()
            )]
        );
        assert_eq!(
            imp::parse_cgroup_v2_path(b"0::/user.slice/cargo_\xff.scope\n"),
            Some(b"/user.slice/cargo_\xff.scope".to_vec())
        );

        // Parent: max 8 GiB, current 7 GiB, inactive_file 2 GiB (50% credit =>
        // 1 GiB) => working_set 6 GiB => avail 2 GiB.
        // Child: max 4 GiB, current 1 GiB, inactive_file 0 => avail 3 GiB.
        // Effective total = min(8, 4) = 4 GiB; effective avail = min(2, 3) = 2 GiB.
        let td = tempfile::tempdir().unwrap();
        let root_mnt = td.path().join("root_cg");
        let parent = root_mnt.join("user.slice");
        let child = parent.join("cargo.scope");
        fs::create_dir_all(&child).unwrap();
        let gib = 1024u64 * 1024 * 1024;
        fs::write(parent.join("memory.max"), format!("{}\n", 8 * gib)).unwrap();
        fs::write(parent.join("memory.current"), format!("{}\n", 7 * gib)).unwrap();
        fs::write(
            parent.join("memory.stat"),
            format!("anon 0\ninactive_file {}\n", 2 * gib),
        )
        .unwrap();
        fs::write(child.join("memory.max"), format!("{}\n", 4 * gib)).unwrap();
        fs::write(child.join("memory.current"), format!("{}\n", gib)).unwrap();
        fs::write(child.join("memory.stat"), "inactive_file 0\n").unwrap();

        let cg = imp::probe_cgroup_v2_ancestors(&root_mnt, b"/user.slice/cargo.scope").unwrap();
        assert_eq!(cg.total, 4 * gib);
        assert_eq!(cg.available, 2 * gib);

        // Multi-mount aggregation: subtree mount exposes only `/cargo.scope`
        // (looser 4 GiB / 3 GiB avail), while root `/` mount exposes a stricter
        // `/user.slice` ancestor (2 GiB / 512 MiB avail). Aggregating all
        // matching mounts must capture the stricter ancestor!
        let subtree_mnt = td.path().join("subtree_cg");
        let subtree_child = subtree_mnt.join("cargo.scope");
        fs::create_dir_all(&subtree_child).unwrap();
        fs::write(subtree_mnt.join("memory.max"), "max\n").unwrap();
        fs::write(subtree_child.join("memory.max"), format!("{}\n", 4 * gib)).unwrap();
        fs::write(subtree_child.join("memory.current"), format!("{}\n", gib)).unwrap();
        fs::write(subtree_child.join("memory.stat"), "inactive_file 0\n").unwrap();

        let stricter_avail = 512 * 1024 * 1024u64;
        fs::write(parent.join("memory.max"), format!("{}\n", 2 * gib)).unwrap();
        fs::write(
            parent.join("memory.current"),
            format!("{}\n", 2 * gib - stricter_avail),
        )
        .unwrap();
        fs::write(parent.join("memory.stat"), "inactive_file 0\n").unwrap();

        let agg = imp::probe_cgroup_v2_all_mounts(&[
            (subtree_mnt, b"/cargo.scope".to_vec()),
            (root_mnt, b"/user.slice/cargo.scope".to_vec()),
        ])
        .unwrap();
        assert_eq!(agg.total, 2 * gib);
        assert_eq!(agg.available, stricter_avail);
    }

    #[cfg(unix)]
    #[test]
    fn slot_lock_has_cloexec_flag() {
        use std::os::unix::io::AsRawFd;

        let td = tempfile::tempdir().unwrap();
        let c = make_controller(
            td.path(),
            1,
            MinFreeMemory::Disabled,
            100,
            256 * 1024 * 1024,
            false,
            None,
        );
        let est = test_est("child", 256 * 1024 * 1024);
        let permit = match c.try_acquire(&est) {
            AdmissionDecision::Granted(p) => p,
            _ => panic!("expected grant"),
        };
        let PermitKind::Slot {
            lock: Some(ref file),
            ..
        } = permit.kind
        else {
            panic!("expected file-backed slot permit");
        };
        // SAFETY: `file` is an open file descriptor owned by `permit`.
        let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFD) };
        assert!(
            flags >= 0,
            "fcntl(F_GETFD) failed: {}",
            io::Error::last_os_error()
        );
        assert_ne!(
            flags & libc::FD_CLOEXEC,
            0,
            "slot lock FD must set FD_CLOEXEC so spawned children cannot inherit it"
        );
    }
}
