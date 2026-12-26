//! This module handles the locking logic during compilation.

use crate::util::flock;
use crate::{
    CargoResult, GlobalContext,
    compiler::{BuildRunner, Unit},
    util::{FileLock, Filesystem},
};

use anyhow::bail;
use cargo_util::collections::{HashMap, HashSet};
use std::{
    collections::hash_map::Entry,
    ffi::{OsStr, OsString},
    fmt::{Display, Formatter},
    fs::TryLockError,
    path::{Path, PathBuf},
    sync::{Mutex, RwLock},
    time::{Duration, Instant},
};
use tracing::instrument;

pub(super) const GC_LOCK_FILE: &str = ".cargo-gc-lock";
const UNIT_GC_LOCK_SUFFIX: &str = ".gc-lock";
const DEFAULT_LOCK_REUSE_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_LOCK_WAIT_TIMEOUT: Duration = Duration::from_secs(600);

/// Result of checking whether a shared unit was already built by another Cargo
/// while this build waited for its lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReuseStatus {
    /// Output on disk matches our exact inputs; safe to reuse under a shared lock.
    Reusable,
    /// Unit is still being built or its fingerprint/marker is not yet complete.
    NotReady,
    /// Unit on disk is definitively incompatible with this build (e.g. bound to
    /// another checkout, unverified, env mismatch, external dep-info file, or
    /// mismatched fingerprint hash).
    NotReusable(&'static str),
}

/// Concrete lock/execution decision produced once by [`LockManager::lock_or_reuse`]
/// and shared with the compile job body so a job holding only a shared lock can
/// never accidentally enter the compile/write path on a second check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitAccess {
    Pending,
    SharedReuse,
    ExclusiveBuild,
}

#[expect(clippy::disallowed_methods, reason = "fork-only lock wait knob")]
pub(crate) fn lock_reuse_timeout() -> Duration {
    std::env::var("CARGO_LOCK_REUSE_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_LOCK_REUSE_TIMEOUT)
}

#[expect(clippy::disallowed_methods, reason = "fork-only lock wait knob")]
pub(crate) fn lock_wait_timeout(reuse_timeout: Duration) -> Duration {
    std::env::var("CARGO_LOCK_WAIT_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or_else(|| DEFAULT_LOCK_WAIT_TIMEOUT.max(reuse_timeout))
}

/// Non-blocking unit-lock specification attached to a dirty [`super::Job`] so
/// `DrainState` can probe unit readiness immediately after acquiring an
/// admission permit — before committing worker threads, jobserver tokens, or
/// `"Compiling"` status.
#[derive(Clone)]
pub struct UnitLockSpec {
    pub lock: LockKey,
    pub reuse: Option<(
        std::sync::Arc<Mutex<UnitAccess>>,
        std::sync::Arc<dyn Fn() -> ReuseStatus + Send + Sync>,
    )>,
}

/// RAII guard for an exclusive unit lock pre-acquired by `DrainState` before
/// spawning a Dirty worker. Dropping while armed immediately unlocks the file
/// on pre-spawn errors, compilation failures, or panics.
pub struct PreAcquiredExclusive {
    lock_manager: std::sync::Arc<LockManager>,
    lock: LockKey,
    active: bool,
}

impl PreAcquiredExclusive {
    /// Disarms the guard after the lock has been successfully downgraded to a
    /// shared lock.
    pub fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for PreAcquiredExclusive {
    fn drop(&mut self) {
        if self.active {
            let _ = self.lock_manager.unlock(&self.lock);
        }
    }
}

/// Outcome of a single non-blocking unit-lock probe performed by `DrainState`.
pub enum UnitReadiness {
    /// Exclusive lock is now held by this Cargo (and `UnitAccess` is set to
    /// `ExclusiveBuild` if shared); run dirty work holding both the guard and
    /// admission permit.
    ExclusiveAcquired(PreAcquiredExclusive),
    /// Shared lock is now held and `check_reuse` verified compatibility
    /// (including post-downgrade revalidation); caller should drop the
    /// admission permit and run the reuse path.
    SharedReuse,
    /// Unit lock is contended (or post-downgrade revalidation detected a
    /// concurrent replacement). Neither exclusive nor shared lock is held;
    /// caller must drop the admission permit and defer this unit.
    Contended {
        /// Present when no writer held the exclusive lock, yet the unit on disk
        /// was `NotReady` or `NotReusable(reason)` (counts toward
        /// `not_reusable_timeout`).
        stalled_reason: Option<&'static str>,
    },
}

/// Name of the sibling GC lock file for a unit directory `<hash>` inside
/// `build/<pkg>/`. Keeping the lock per-unit (outside the removable unit
/// directory) protects queued dirty units without blocking GC from reclaiming
/// other stale hashes of the same package.
pub(super) fn unit_gc_lock_name(unit_name: &OsStr) -> OsString {
    let mut name = OsString::from(".");
    name.push(unit_name);
    name.push(UNIT_GC_LOCK_SUFFIX);
    name
}

/// Full path of the per-unit GC lock file for `unit_dir` (`build/<pkg>/<hash>`).
pub(super) fn unit_gc_lock_path(pkg_dir: &Path, unit_dir: &Path) -> Option<PathBuf> {
    Some(pkg_dir.join(unit_gc_lock_name(unit_dir.file_name()?)))
}

/// Whether `name` is a GC lock file (package-level or per-unit) inside `build/<pkg>/`.
pub(super) fn is_gc_lock_file(name: &OsStr) -> bool {
    name == GC_LOCK_FILE
        || name
            .to_str()
            .is_some_and(|s| s.starts_with('.') && s.ends_with(UNIT_GC_LOCK_SUFFIX))
}

/// RAII guard for a raw locked `fs::File` inside [`LockManager::lock_or_reuse`],
/// ensuring an acquired exclusive lock is immediately unlocked if `check_reuse`
/// panics or `downgrade_to_shared` fails before ownership transfers to the job.
struct FileUnlockGuard<'a> {
    file: &'a std::fs::File,
    active: bool,
}

impl Drop for FileUnlockGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = flock::unlock(self.file);
        }
    }
}

/// A struct to store the lock handles for build units during compilation.
pub struct LockManager {
    locks: RwLock<HashMap<LockKey, FileLock>>,
    gc_locks: Mutex<HashMap<PathBuf, FileLock>>,
}

impl LockManager {
    pub fn new() -> Self {
        Self {
            locks: RwLock::new(HashMap::default()),
            gc_locks: Mutex::new(HashMap::default()),
        }
    }

    /// Pre-acquires shared locks on every unit in `bcx.unit_graph` in a
    /// deterministic sorted order before `build_map` and `fingerprint::calculate`
    /// read any disk state, eliminating Fresh-path TOCTOU between recursive
    /// dependency fingerprinting and locking. Respects `CARGO_LOCK_WAIT_TIMEOUT_MS`.
    pub fn lock_all_shared(&self, build_runner: &BuildRunner<'_, '_>) -> CargoResult<()> {
        let wait_timeout = lock_wait_timeout(lock_reuse_timeout());
        let deadline = Instant::now() + wait_timeout;
        let mut units: Vec<(&Unit, LockKey)> = build_runner
            .bcx
            .unit_graph
            .keys()
            .map(|u| (u, LockKey::from_unit(build_runner, u)))
            .collect();
        units.sort_by(|(_, a), (_, b)| a.0.cmp(&b.0));
        for (unit, _) in units {
            if let Err(e) = self.lock_shared_with_deadline(build_runner, unit, deadline) {
                self.locks.write().unwrap().clear();
                self.gc_locks.lock().unwrap().clear();
                return Err(e);
            }
        }
        Ok(())
    }

    fn lock_shared_with_deadline(
        &self,
        build_runner: &BuildRunner<'_, '_>,
        unit: &Unit,
        deadline: Instant,
    ) -> CargoResult<LockKey> {
        let key = LockKey::from_unit(build_runner, unit);
        tracing::Span::current().record("key", key.0.to_str());

        if self.locks.read().unwrap().contains_key(&key) {
            return Ok(key);
        }

        if !crate::workspace::features::is_fork_defaults_disabled() {
            let unit_dir = key.0.parent().unwrap();
            let pkg_dir = unit_dir.parent().unwrap().to_path_buf();
            if let Some(gc_lock_path) = unit_gc_lock_path(&pkg_dir, unit_dir) {
                let lock_name = unit_gc_lock_name(unit_dir.file_name().unwrap());
                let mut gc_locks = self.gc_locks.lock().unwrap();
                if let Entry::Vacant(entry) = gc_locks.entry(gc_lock_path) {
                    let fs = Filesystem::new(pkg_dir);
                    let lock = try_open_current_lock_with_deadline(&fs, &lock_name, deadline)?;
                    entry.insert(lock);
                }
            }
        }

        let fs = Filesystem::new(key.0.clone());
        let mut backoff = Duration::from_millis(10);
        let mut reported_wait = false;
        let lock = loop {
            if let Some(lock) = fs.try_open_ro_shared_create(&key.0)? {
                break lock;
            }
            if !std::mem::replace(&mut reported_wait, true) {
                build_runner.bcx.gctx.shell().status_with_color(
                    "Blocking",
                    format!(
                        "waiting for file lock on {} ({})",
                        unit.pkg.name(),
                        build_runner.files().unit_hash(unit)
                    ),
                    &crate::util::style::NOTE,
                )?;
            }
            let now = Instant::now();
            if now >= deadline {
                bail!(
                    "timed out waiting for shared lock on `{key}` during build preparation; \
                     retry with `CARGO_SHARE_WORKSPACE_UNITS=0` or `CARGO_FORK_ISOLATED=1`"
                );
            }
            let remaining = deadline.saturating_duration_since(now);
            std::thread::sleep(backoff.min(remaining));
            backoff = (backoff * 2).min(Duration::from_secs(1));
        };
        self.locks.write().unwrap().insert(key.clone(), lock);
        Ok(key)
    }

    /// Takes a shared lock on a given [`Unit`]
    /// This prevents other Cargo instances from compiling (writing) to
    /// this build unit.
    ///
    /// If this `LockManager` already holds the shared lock (e.g. via
    /// [`Self::lock_all_shared`]), returns the existing [`LockKey`] immediately.
    ///
    /// This function returns a [`LockKey`] which can be used to
    /// upgrade/unlock the lock.
    #[instrument(skip_all, fields(key))]
    pub fn lock_shared(
        &self,
        build_runner: &BuildRunner<'_, '_>,
        unit: &Unit,
    ) -> CargoResult<LockKey> {
        let key = LockKey::from_unit(build_runner, unit);
        tracing::Span::current().record("key", key.0.to_str());

        if self.locks.read().unwrap().contains_key(&key) {
            return Ok(key);
        }

        if !crate::workspace::features::is_fork_defaults_disabled() {
            // Dirty units release their write lock while queued. Keep GC away
            // from this specific unit until all jobs finish, using a sibling
            // lock outside the removable unit directory so other stale hashes
            // of the same package can still be collected concurrently.
            let unit_dir = key.0.parent().unwrap();
            let pkg_dir = unit_dir.parent().unwrap().to_path_buf();
            if let Some(gc_lock_path) = unit_gc_lock_path(&pkg_dir, unit_dir) {
                let lock_name = unit_gc_lock_name(unit_dir.file_name().unwrap());
                let mut gc_locks = self.gc_locks.lock().unwrap();
                if let Entry::Vacant(entry) = gc_locks.entry(gc_lock_path) {
                    let fs = Filesystem::new(pkg_dir);
                    let lock = open_current_lock(|| {
                        fs.open_ro_shared_create(
                            &lock_name,
                            build_runner.bcx.gctx,
                            "unit build directory",
                        )
                    })?;
                    entry.insert(lock);
                }
            }
        }

        let mut locks = self.locks.write().unwrap();
        if let Some(lock) = locks.get_mut(&key) {
            tracing::trace!("waiting for a shared lock on {key}");
            flock::lock_shared(lock.file())?;
        } else {
            let fs = Filesystem::new(key.0.clone());
            let lock_msg = format!(
                "{} ({})",
                unit.pkg.name(),
                build_runner.files().unit_hash(unit)
            );
            let lock = fs.open_ro_shared_create(&key.0, build_runner.bcx.gctx, &lock_msg)?;
            locks.insert(key.clone(), lock);
        }

        Ok(key)
    }

    pub fn release_gc_lock(&self, key: &LockKey) {
        let Some(unit_dir) = key.0.parent() else {
            return;
        };
        let Some(pkg_dir) = unit_dir.parent() else {
            return;
        };
        if let Some(gc_lock_path) = unit_gc_lock_path(pkg_dir, unit_dir) {
            self.gc_locks.lock().unwrap().remove(&gc_lock_path);
        }
    }

    pub fn release_gc_locks(&self) {
        self.gc_locks.lock().unwrap().clear();
    }

    /// Retains (or re-acquires while unit shared locks are still held) shared
    /// per-unit GC locks for the given unit directories so `Compilation` can
    /// protect queued test binaries against concurrent `collect_superseded` or
    /// periodic GC until `cargo test` finishes executing them.
    pub fn retain_unit_gc_locks(
        &self,
        gctx: &GlobalContext,
        unit_dirs: impl IntoIterator<Item = PathBuf>,
    ) -> CargoResult<Vec<FileLock>> {
        let mut retained = Vec::new();
        let mut seen = HashSet::default();
        let mut gc_locks = self.gc_locks.lock().unwrap();
        for unit_dir in unit_dirs {
            let Some(pkg_dir) = unit_dir.parent() else {
                continue;
            };
            let Some(gc_lock_path) = unit_gc_lock_path(pkg_dir, &unit_dir) else {
                continue;
            };
            if !seen.insert(gc_lock_path.clone()) {
                continue;
            }
            if let Some(lock) = gc_locks.remove(&gc_lock_path) {
                retained.push(lock);
            } else if let Some(unit_name) = unit_dir.file_name() {
                let lock_name = unit_gc_lock_name(unit_name);
                let fs = Filesystem::new(pkg_dir.to_path_buf());
                let lock = open_current_lock(|| {
                    fs.open_ro_shared_create(&lock_name, gctx, "test unit build directory")
                })?;
                retained.push(lock);
            }
        }
        Ok(retained)
    }

    /// Single non-blocking unit-readiness probe used by `DrainState` when
    /// cross-process admission is active. Never sleeps and never holds an
    /// exclusive lock on `Contended`, allowing the scheduler to immediately
    /// drop the admission permit and release unused jobserver capacity.
    #[instrument(skip(self, spec))]
    pub fn try_acquire_unit_nonblocking(
        self: &std::sync::Arc<Self>,
        spec: &UnitLockSpec,
    ) -> CargoResult<UnitReadiness> {
        let locks = self.locks.read().unwrap();
        let Some(lock) = locks.get(&spec.lock) else {
            bail!("lock was not found in lock manager: {}", spec.lock);
        };
        let file = lock.file();
        match flock::try_lock_exclusive(file) {
            Ok(()) => {
                let mut guard = FileUnlockGuard { file, active: true };
                if let Some((access, check_reuse)) = &spec.reuse {
                    match check_reuse() {
                        ReuseStatus::Reusable => {
                            match flock::try_downgrade_to_shared(file) {
                                Ok(()) => {
                                    guard.active = false;
                                }
                                Err(TryLockError::WouldBlock) => {
                                    // `guard` unlocks `file` if our exclusive lock is still held.
                                    tracing::trace!(
                                        "{} contended during non-blocking downgrade, deferring",
                                        spec.lock
                                    );
                                    return Ok(UnitReadiness::Contended {
                                        stalled_reason: None,
                                    });
                                }
                                Err(TryLockError::Error(err)) => {
                                    return Err(err.into());
                                }
                            }
                            if check_reuse() == ReuseStatus::Reusable {
                                *access.lock().unwrap() = UnitAccess::SharedReuse;
                                tracing::trace!(
                                    "reusing {} after acquiring exclusive lock",
                                    spec.lock
                                );
                                return Ok(UnitReadiness::SharedReuse);
                            }
                            flock::unlock(file)?;
                            tracing::trace!(
                                "{} changed during non-atomic downgrade, deferring",
                                spec.lock
                            );
                            return Ok(UnitReadiness::Contended {
                                stalled_reason: None,
                            });
                        }
                        ReuseStatus::NotReady => {
                            tracing::trace!("building {} (not ready)", spec.lock);
                        }
                        ReuseStatus::NotReusable(reason) => {
                            tracing::trace!("building {} (not reusable: {reason})", spec.lock);
                        }
                    }
                    *access.lock().unwrap() = UnitAccess::ExclusiveBuild;
                }
                guard.active = false;
                Ok(UnitReadiness::ExclusiveAcquired(PreAcquiredExclusive {
                    lock_manager: std::sync::Arc::clone(self),
                    lock: spec.lock.clone(),
                    active: true,
                }))
            }
            Err(TryLockError::WouldBlock) => {
                let Some((access, check_reuse)) = &spec.reuse else {
                    return Ok(UnitReadiness::Contended {
                        stalled_reason: None,
                    });
                };
                match flock::try_lock_shared(file) {
                    Ok(()) => match check_reuse() {
                        ReuseStatus::Reusable => {
                            *access.lock().unwrap() = UnitAccess::SharedReuse;
                            tracing::trace!("reusing {}", spec.lock);
                            Ok(UnitReadiness::SharedReuse)
                        }
                        status => {
                            flock::unlock(file)?;
                            let reason = match status {
                                ReuseStatus::NotReady => {
                                    "unit remained incomplete while no builder held the exclusive lock"
                                }
                                ReuseStatus::NotReusable(r) => r,
                                ReuseStatus::Reusable => unreachable!(),
                            };
                            Ok(UnitReadiness::Contended {
                                stalled_reason: Some(reason),
                            })
                        }
                    },
                    Err(TryLockError::WouldBlock) => Ok(UnitReadiness::Contended {
                        stalled_reason: None,
                    }),
                    Err(TryLockError::Error(e)) => Err(e.into()),
                }
            }
            Err(TryLockError::Error(e)) => Err(e.into()),
        }
    }

    #[instrument(skip(self, on_wait))]
    pub fn lock(&self, key: &LockKey, on_wait: &dyn Fn(String)) -> CargoResult<()> {
        let locks = self.locks.read().unwrap();
        if let Some(lock) = locks.get(&key) {
            match flock::try_lock_exclusive(lock.file()) {
                Ok(()) => return Ok(()),
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(e)) => return Err(e.into()),
            }
            tracing::trace!("waiting for an exclusive lock on {key}");
            on_wait(format!("waiting for file lock on {key}"));
            flock::lock_exclusive(lock.file())?;
        } else {
            bail!("lock was not found in lock manager: {key}");
        }

        Ok(())
    }

    /// Takes an exclusive lock on `key` to build its unit, unless another
    /// Cargo builds it first with compatible inputs.
    ///
    /// Returns [`UnitAccess::ExclusiveBuild`] when this Cargo holds the
    /// exclusive lock and must build the unit, or [`UnitAccess::SharedReuse`]
    /// when it holds a shared lock on a unit that `check_reuse` verified as
    /// already built with matching inputs.
    ///
    /// Every Cargo holds shared locks on the units it built or found fresh
    /// until it exits. Blocking on an exclusive lock while holding those
    /// shared locks deadlocks two Cargos that wait for each other's units.
    /// So this never blocks on an exclusive lock: when one is not available
    /// right away it waits for a shared lock instead, which only waits for a
    /// Cargo that is building the unit right now, and that never waits on
    /// another lock. Once the unit is built elsewhere with matching inputs it
    /// is reused. If the unit is incompatible (`NotReusable`), waiting is
    /// bounded so incompatible concurrent builds fail cleanly instead of
    /// livelocking forever.
    #[instrument(skip(self, check_reuse, on_wait))]
    pub fn lock_or_reuse(
        &self,
        key: &LockKey,
        check_reuse: &dyn Fn() -> ReuseStatus,
        on_wait: &dyn Fn(String),
    ) -> CargoResult<UnitAccess> {
        let reuse_timeout = lock_reuse_timeout();
        let wait_timeout = lock_wait_timeout(reuse_timeout);
        self.lock_or_reuse_with_timeouts(key, check_reuse, reuse_timeout, wait_timeout, on_wait)
    }

    fn lock_or_reuse_with_timeouts(
        &self,
        key: &LockKey,
        check_reuse: &dyn Fn() -> ReuseStatus,
        not_reusable_timeout: Duration,
        overall_timeout: Duration,
        on_wait: &dyn Fn(String),
    ) -> CargoResult<UnitAccess> {
        let locks = self.locks.read().unwrap();
        let Some(lock) = locks.get(key) else {
            bail!("lock was not found in lock manager: {key}");
        };
        let file = lock.file();
        let started = Instant::now();
        let mut backoff = Duration::from_millis(10);
        let mut stalled_since: Option<Instant> = None;
        let mut told = false;
        let mut tell = |what| {
            if !std::mem::replace(&mut told, true) {
                on_wait(what);
            }
        };
        loop {
            let overall_elapsed = started.elapsed();
            if overall_elapsed >= overall_timeout {
                bail!(
                    "timed out after {overall_elapsed:?} waiting for lock on `{key}`; \
                     retry with `CARGO_SHARE_WORKSPACE_UNITS=0` or `CARGO_FORK_ISOLATED=1`"
                );
            }
            match flock::try_lock_exclusive(file) {
                Ok(()) => {
                    // Guard immediately so any panic in `check_reuse` or error
                    // during `downgrade_to_shared` unlocks the exclusive lock.
                    let mut guard = FileUnlockGuard { file, active: true };
                    match check_reuse() {
                        ReuseStatus::Reusable => {
                            flock::downgrade_to_shared(file)?;
                            guard.active = false;
                            // `flock(2)` / Windows lock downgrades are not
                            // guaranteed atomic across platforms: re-verify
                            // under the final shared lock that no other writer
                            // replaced the unit during conversion.
                            if check_reuse() == ReuseStatus::Reusable {
                                tracing::trace!("reusing {key} after acquiring exclusive lock");
                                return Ok(UnitAccess::SharedReuse);
                            }
                            flock::unlock(file)?;
                            let remaining = overall_timeout.saturating_sub(started.elapsed());
                            let sleep_for = backoff.min(remaining);
                            tracing::trace!(
                                "{key} changed during non-atomic downgrade, retrying in {sleep_for:?}"
                            );
                            std::thread::sleep(sleep_for);
                            backoff = (backoff * 2).min(Duration::from_secs(1));
                            continue;
                        }
                        ReuseStatus::NotReady => {
                            tracing::trace!("building {key} (not ready)");
                        }
                        ReuseStatus::NotReusable(reason) => {
                            tracing::trace!("building {key} (not reusable: {reason})");
                        }
                    }
                    guard.active = false;
                    return Ok(UnitAccess::ExclusiveBuild);
                }
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(e)) => return Err(e.into()),
            }
            match flock::try_lock_shared(file) {
                Ok(()) => {
                    // No writer holds the exclusive lock right now; check if
                    // the unit on disk is complete and compatible.
                    match check_reuse() {
                        ReuseStatus::Reusable => {
                            tracing::trace!("reusing {key}");
                            return Ok(UnitAccess::SharedReuse);
                        }
                        status => {
                            flock::unlock(file)?;
                            tell(format!("waiting for other builds to release {key}"));
                            let reason = match status {
                                ReuseStatus::NotReady => {
                                    "unit remained incomplete while no builder held the exclusive lock"
                                }
                                ReuseStatus::NotReusable(r) => r,
                                ReuseStatus::Reusable => unreachable!(),
                            };
                            let since = *stalled_since.get_or_insert_with(Instant::now);
                            let elapsed = since.elapsed();
                            if elapsed >= not_reusable_timeout {
                                bail!(
                                    "timed out after {elapsed:?} waiting for exclusive lock on `{key}`: \
                                     unit is held by another build and cannot be reused ({reason}); \
                                     retry with `CARGO_SHARE_WORKSPACE_UNITS=0` or `CARGO_FORK_ISOLATED=1`"
                                );
                            }
                            let remaining = not_reusable_timeout
                                .saturating_sub(elapsed)
                                .min(overall_timeout.saturating_sub(started.elapsed()));
                            let sleep_for = backoff.min(remaining);
                            tracing::trace!(
                                "{key} is held and not reusable ({reason}), retrying in {sleep_for:?}"
                            );
                            std::thread::sleep(sleep_for);
                        }
                    }
                }
                Err(TryLockError::WouldBlock) => {
                    // An active writer holds the exclusive lock right now; wait
                    tell(format!("waiting for file lock on {key}"));
                    // patiently within `overall_timeout` without tripping the
                    // shorter `not_reusable_timeout`.
                    let remaining = overall_timeout.saturating_sub(overall_elapsed);
                    let sleep_for = backoff.min(remaining);
                    tracing::trace!(
                        "{key} is actively being built by another Cargo, retrying in {sleep_for:?}"
                    );
                    std::thread::sleep(sleep_for);
                }
                Err(TryLockError::Error(e)) => return Err(e.into()),
            }
            backoff = (backoff * 2).min(Duration::from_secs(1));
        }
    }

    /// Upgrades an existing exclusive lock into a shared lock.
    #[instrument(skip(self))]
    pub fn downgrade_to_shared(&self, key: &LockKey) -> CargoResult<()> {
        let locks = self.locks.read().unwrap();
        let Some(lock) = locks.get(key) else {
            bail!("lock was not found in lock manager: {key}");
        };
        flock::downgrade_to_shared(lock.file())?;
        Ok(())
    }

    #[instrument(skip(self))]
    pub fn unlock(&self, key: &LockKey) -> CargoResult<()> {
        let locks = self.locks.read().unwrap();
        if let Some(lock) = locks.get(key) {
            flock::unlock(lock.file())?;
        };

        Ok(())
    }
}

/// Takes the lock `open` returns until it is the lock of the file now at its
/// path. GC removes the lock file of an empty package, possibly while a builder
/// waits on it. A lock on that unlinked file guards nothing, so the builder
/// locks the new file instead.
fn open_current_lock(mut open: impl FnMut() -> CargoResult<FileLock>) -> CargoResult<FileLock> {
    loop {
        let lock = open()?;
        if is_current_lock(lock.file(), lock.path()) {
            return Ok(lock);
        }
        tracing::debug!("{} was replaced while locking it", lock.path().display());
    }
}

/// Non-blocking, deadline-bounded counterpart to [`open_current_lock`] used
/// during build preparation so `.gc-lock` acquisition also obeys
/// `CARGO_LOCK_WAIT_TIMEOUT_MS`.
fn try_open_current_lock_with_deadline(
    fs: &Filesystem,
    lock_name: &OsStr,
    deadline: Instant,
) -> CargoResult<FileLock> {
    let mut backoff = Duration::from_millis(10);
    loop {
        if let Some(lock) = fs.try_open_ro_shared_create(lock_name)? {
            if is_current_lock(lock.file(), lock.path()) {
                return Ok(lock);
            }
            tracing::debug!("{} was replaced while locking it", lock.path().display());
        }
        let now = Instant::now();
        if now >= deadline {
            bail!(
                "timed out waiting for GC lock `{}` during build preparation; \
                 retry with `CARGO_SHARE_WORKSPACE_UNITS=0` or `CARGO_FORK_ISOLATED=1`",
                fs.as_path_unlocked().join(lock_name).display()
            );
        }
        let remaining = deadline.saturating_duration_since(now);
        std::thread::sleep(backoff.min(remaining));
        backoff = (backoff * 2).min(Duration::from_secs(1));
    }
}

/// Whether `path` still names the open `file`. Missing paths also return false.
#[cfg(unix)]
pub(super) fn is_current_lock(file: &std::fs::File, path: &std::path::Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (file.metadata(), std::fs::metadata(path)) {
        (Ok(locked), Ok(current)) => locked.dev() == current.dev() && locked.ino() == current.ino(),
        _ => false,
    }
}

/// Non-Unix platforms retain the existing behavior without an identity check.
#[cfg(not(unix))]
pub(super) fn is_current_lock(_file: &std::fs::File, _path: &std::path::Path) -> bool {
    true
}

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct LockKey(PathBuf);

impl LockKey {
    fn from_unit(build_runner: &BuildRunner<'_, '_>, unit: &Unit) -> Self {
        Self(build_runner.files().build_unit_lock(unit))
    }
}

impl Display for LockKey {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.display())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::GlobalContext;
    use std::os::unix::fs::MetadataExt;

    #[test]
    fn lock_is_retaken_when_its_file_is_replaced() {
        let tmp = std::env::temp_dir().join(format!("locking-replaced-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let gctx = GlobalContext::default().unwrap();
        let fs = Filesystem::new(tmp.clone());
        let lock_path = tmp.join(GC_LOCK_FILE);
        let mut opened: Vec<()> = Vec::new();
        let lock = open_current_lock(|| {
            let lock = fs.open_ro_shared_create(GC_LOCK_FILE, &gctx, "test")?;
            opened.push(());
            // GC drops an empty package while the builder waits for its lock.
            if opened.len() == 1 {
                std::fs::remove_file(&lock_path)?;
                std::fs::remove_dir(&tmp)?;
            } else if opened.len() == 2 {
                std::fs::remove_file(&lock_path)?;
            }
            Ok(lock)
        })
        .unwrap();
        assert_eq!(opened.len(), 3);
        assert!(is_current_lock(lock.file(), lock.path()));
        let current = std::fs::metadata(&lock_path).unwrap();
        let held = lock.file().metadata().unwrap();
        assert_eq!((held.dev(), held.ino()), (current.dev(), current.ino()));
        drop(lock);
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn lock_of_an_unlinked_file_is_not_current() {
        let tmp = std::env::temp_dir().join(format!("locking-unlinked-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let gctx = GlobalContext::default().unwrap();
        let fs = Filesystem::new(tmp.clone());
        let lock = fs
            .open_ro_shared_create(GC_LOCK_FILE, &gctx, "test")
            .unwrap();
        assert!(is_current_lock(lock.file(), lock.path()));
        std::fs::remove_file(tmp.join(GC_LOCK_FILE)).unwrap();
        assert!(!is_current_lock(lock.file(), lock.path()));
        std::fs::write(tmp.join(GC_LOCK_FILE), "").unwrap();
        assert!(!is_current_lock(lock.file(), lock.path()));
        drop(lock);
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn lock_or_reuse_times_out_on_non_reusable_unit() {
        let tmp = std::env::temp_dir().join(format!("locking-timeout-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let gctx = GlobalContext::default().unwrap();
        let lock_path = tmp.join(".lock");
        let fs = Filesystem::new(tmp.clone());
        // Another reader holds a shared lock on the same file.
        let other_reader = fs.open_ro_shared_create(".lock", &gctx, "other").unwrap();

        let manager = LockManager::new();
        let key = LockKey(lock_path.clone());
        let our_lock = fs.open_ro_shared_create(".lock", &gctx, "ours").unwrap();
        flock::unlock(our_lock.file()).unwrap();
        manager.locks.write().unwrap().insert(key.clone(), our_lock);

        let err = manager
            .lock_or_reuse_with_timeouts(
                &key,
                &|| ReuseStatus::NotReusable("environment variable mismatch"),
                Duration::from_millis(80),
                Duration::from_secs(5),
                &|_| {},
            )
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("cannot be reused"), "{msg}");
        assert!(msg.contains("environment variable mismatch"), "{msg}");
        assert!(msg.contains("CARGO_FORK_ISOLATED=1"), "{msg}");

        // Persistent `NotReady` while no writer holds the exclusive lock must
        // also time out instead of looping forever.
        let err_not_ready = manager
            .lock_or_reuse_with_timeouts(
                &key,
                &|| ReuseStatus::NotReady,
                Duration::from_millis(80),
                Duration::from_secs(5),
                &|_| {},
            )
            .unwrap_err();
        let msg_nr = err_not_ready.to_string();
        assert!(msg_nr.contains("remained incomplete"), "{msg_nr}");

        // Once the other reader drops its shared lock, acquiring exclusive lock
        // and seeing `Reusable` immediately downgrades and returns `SharedReuse`.
        drop(other_reader);
        let decision = manager
            .lock_or_reuse_with_timeouts(
                &key,
                &|| ReuseStatus::Reusable,
                Duration::from_secs(5),
                Duration::from_secs(5),
                &|_| {},
            )
            .unwrap();
        assert_eq!(decision, UnitAccess::SharedReuse);
        // Verify another reader can still take a shared lock (i.e. we downgraded).
        let third_reader = fs.open_ro_shared_create(".lock", &gctx, "third").unwrap();
        drop(third_reader);
        drop(manager);
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn nonblocking_unit_probe_handles_contention_reuse_and_downgrade_race() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let td = tempfile::tempdir().unwrap();
        let unit_dir = td.path().join("unit");
        std::fs::create_dir_all(&unit_dir).unwrap();
        let gctx = GlobalContext::default().unwrap();
        let fs = Filesystem::new(unit_dir.clone());
        let lock_path = unit_dir.join(".lock");

        let manager = Arc::new(LockManager::new());
        let key = LockKey(lock_path);
        let our_lock = fs.open_ro_shared_create(".lock", &gctx, "ours").unwrap();
        flock::unlock(our_lock.file()).unwrap();
        manager.locks.write().unwrap().insert(key.clone(), our_lock);

        // 1. Peer holds shared lock while unit is NotReusable => Contended with
        //    stalled_reason, and neither lock is retained.
        let peer_shared = fs.open_ro_shared_create(".lock", &gctx, "peer").unwrap();
        let access = Arc::new(Mutex::new(UnitAccess::Pending));
        let spec_not_reusable = UnitLockSpec {
            lock: key.clone(),
            reuse: Some((
                Arc::clone(&access),
                Arc::new(|| ReuseStatus::NotReusable("env mismatch")),
            )),
        };
        match manager
            .try_acquire_unit_nonblocking(&spec_not_reusable)
            .unwrap()
        {
            UnitReadiness::Contended { stalled_reason } => {
                assert_eq!(stalled_reason, Some("env mismatch"));
            }
            _ => panic!("expected Contended while peer holds shared lock"),
        }

        // 2. Peer holds shared lock while unit IS Reusable => SharedReuse.
        let spec_reusable = UnitLockSpec {
            lock: key.clone(),
            reuse: Some((Arc::clone(&access), Arc::new(|| ReuseStatus::Reusable))),
        };
        assert!(matches!(
            manager
                .try_acquire_unit_nonblocking(&spec_reusable)
                .unwrap(),
            UnitReadiness::SharedReuse
        ));
        assert_eq!(*access.lock().unwrap(), UnitAccess::SharedReuse);
        manager.unlock(&key).unwrap();
        drop(peer_shared);

        // 3. Simulated non-atomic downgrade race: first `check_reuse` returns
        //    `Reusable`, post-downgrade revalidation returns `NotReady` =>
        //    returns `Contended` and leaves the lock UNLOCKED.
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cl = Arc::clone(&calls);
        let access2 = Arc::new(Mutex::new(UnitAccess::Pending));
        let spec_race = UnitLockSpec {
            lock: key.clone(),
            reuse: Some((
                Arc::clone(&access2),
                Arc::new(move || {
                    if calls_cl.fetch_add(1, Ordering::SeqCst) == 0 {
                        ReuseStatus::Reusable
                    } else {
                        ReuseStatus::NotReady
                    }
                }),
            )),
        };
        assert!(matches!(
            manager.try_acquire_unit_nonblocking(&spec_race).unwrap(),
            UnitReadiness::Contended {
                stalled_reason: None
            }
        ));
        // Prove lock was unlocked after failed revalidation: another exclusive
        // lock succeeds immediately.
        let other_ex = fs.try_open_rw_exclusive_create(".lock").unwrap();
        assert!(other_ex.is_some());
        drop(other_ex);

        // 4. Uncontended non-reusable unit => ExclusiveAcquired with RAII guard
        //    that unlocks automatically on drop unless disarmed.
        let spec_ex = UnitLockSpec {
            lock: key.clone(),
            reuse: Some((Arc::clone(&access2), Arc::new(|| ReuseStatus::NotReady))),
        };
        let guard = match manager.try_acquire_unit_nonblocking(&spec_ex).unwrap() {
            UnitReadiness::ExclusiveAcquired(g) => g,
            _ => panic!("expected ExclusiveAcquired"),
        };
        assert!(fs.try_open_ro_shared_create(".lock").unwrap().is_none());
        drop(guard);
        assert!(fs.try_open_ro_shared_create(".lock").unwrap().is_some());
    }
}
