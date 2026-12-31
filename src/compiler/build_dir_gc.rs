//! Automatic garbage collection of the build-dir.
//!
//! Every distinct set of features, profile settings, `RUSTFLAGS` or compiler
//! version produces new build units (see `compute_metadata`) instead of
//! overwriting old ones, so without cleanup the build-dir only ever grows.
//!
//! After each successful build this module:
//!
//! 1. Marks every build unit of the current unit graph as used by touching
//!    `<build-unit>/.cargo-last-use`.
//! 2. At most once per `build.gc.frequency`, collects the whole build-dir of
//!    the workspace (every `[<target>]/<profile>/` in it) as one pool. Oldest
//!    first, it removes
//!    * build units (`build/<pkg>/<hash>/`) not used for `build.gc.max-unused`,
//!    * incremental session dirs (`incremental/<crate>-<id>/`) likewise, and
//!      all but the `build.gc.keep-incremental` (default [`DEFAULT_KEEP_INCREMENTAL`])
//!      most recent of each crate (every checkout, feature set and profile gets its own),
//!    * leftovers from the old layout (`deps/`, `.fingerprint/`,
//!      `build/<pkg>-<hash>/`),
//!
//!    * entries of `tmp/` (`CARGO_TARGET_TMPDIR`) and abandoned test staging
//!      directories unused for `build.gc.max-unused`. Test snapshots also
//!      have a grace period from the first observation of an unlocked lock,
//!
//!    then keeps removing the least recently used ones while the build-dir is
//!    larger than `build.gc.max-size`.
//! 3. With `build.gc.clean-foreign-outputs = true`, remove single-link
//!    target binaries and libraries with dep-info after `build.gc.max-unused`.
//!    A single link cannot distinguish a stale fork output from stock Cargo.
//!
//! The build-dir shared by all projects for registry and git dependencies
//! (see [`Workspace::shared_deps_dir`]) is collected the same way, after the
//! build-dir of the workspace, with its own limits: units unused for
//! `build.gc.shared-max-unused` (7 days by default) are removed, then the least
//! recently used ones while it is larger than `build.gc.shared-max-size`
//! (50 GiB by default). Projects use it at different times, so a day without
//! a build of one project must not throw away its dependencies.
//!
//! A dependency is rebuilt in a new unit whenever anything below it changes
//! (a `cargo update`, another project's lockfile, a new upstream snapshot), so
//! the shared build-dir collects many variants of the same crate with the same
//! features and flags. Each unit records that variant (`.cargo-variant`); a
//! unit whose variant a newer unit has built since is removed after
//! `build.gc.max-unused` instead of `build.gc.shared-max-unused`. The newest
//! unit of each variant still waits the full week.
//!
//! In the same pass, the build-dirs of other projects in
//! `{cargo-cache-home}/targets/` are collected too, since nothing else would
//! ever collect a project that is not built again (a deleted checkout, a
//! repository you stopped working on, the worktree of a finished task):
//!
//! * a project no build has used for `build.gc.max-unused` loses its
//!   incremental dirs (they only speed up the next edit, and are usually the
//!   larger part of a project) and stale `tmp/` entries; its units stay, so
//!   coming back to it rebuilds nothing,
//! * one no build has used for `build.gc.shared-max-unused` is removed whole;
//!   its dependencies are gone from the shared build-dir by then anyway,
//! * then the least recently built ones are removed whole while all of them
//!   together are larger than `build.gc.projects-max-size` (50 GiB by
//!   default), except those built within the last 6 hours, so that working
//!   on more projects than fit does not rebuild them over and over,
//! * and while the disk has less than 5% free (at most 20 GiB), the least
//!   recently built ones go whatever their age: a full disk fails every
//!   build. `projects-max-size = "none"` turns both off.
//!
//! When `build.gc.clean-foreign-outputs = true` (off by default), directories
//! a Cargo without this build-dir (e.g. the rustup proxy's) left in the
//! target-dir (`./target/<profile>/{deps,incremental,build,.fingerprint}`) are
//! removed once nothing has written to them for an hour and no Cargo holds the
//! target profile's locks.
//!
//! Units of the current build are never removed, nor are units another Cargo
//! holds a lock on (`-Zfine-grain-locking` keeps a shared lock on every unit
//! a build uses), nor incremental dirs a running rustc has locked.
//! Removing anything else is always safe: at worst it is rebuilt. Only the
//! new build-dir layout is handled.
//!
//! [`Workspace::shared_deps_dir`]: crate::workspace::Workspace::shared_deps_dir

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use cargo_util::paths;
use filetime::FileTime;
use tracing::debug;

use crate::compiler::BuildRunner;
use crate::compiler::fingerprint;
use crate::compiler::layout::project_lock_path;
use crate::compiler::locking::{GC_LOCK_FILE, is_gc_lock_file, unit_gc_lock_path};
use crate::compiler::shared_units::{self, OUT_LINKS_DIR, VARIANTS_DIR};
use crate::util::file_size::FileId;
use crate::util::flock;
use crate::util::time_span::maybe_parse_time_span;
use crate::util::{CargoResult, HumanBytes};
use crate::workspace::features;
use crate::workspace::gc::parse_human_size;
use cargo_util::collections::{HashMap, HashSet};

/// Marker touched in every build unit used by a build.
const LAST_USE_FILE: &str = ".cargo-last-use";
/// What a path package's unit is built as apart from its files and those of
/// its dependencies, see [`collect_superseded`].
const SLOT_FILE: &str = ".cargo-slot";
/// The checkouts that used a path package's unit, one per line.
const USERS_FILE: &str = ".cargo-users";
/// The crate, target, features, profile and flags of a shared unit: what
/// stays the same when only its dependencies change.
const VARIANT_FILE: &str = ".cargo-variant";
/// Marker recording when a build-dir was last collected.
const LAST_GC_FILE: &str = ".cargo-gc-last";
/// `<unix seconds> <bytes>` lines: what each recent build used.
const BUILD_SIZES_FILE: &str = ".cargo-gc-sizes";
/// The size of a whole project build-dir when it was last measured.
const SIZE_CACHE_FILE: &str = ".cargo-gc-du";

const DEFAULT_MAX_UNUSED: Duration = Duration::from_secs(24 * 60 * 60);
const DEFAULT_SHARED_MAX_UNUSED: Duration = Duration::from_secs(7 * 24 * 60 * 60);
const DEFAULT_SHARED_MAX_SIZE: u64 = 50 * 1024 * 1024 * 1024;
const DEFAULT_PROJECTS_MAX_SIZE: u64 = 50 * 1024 * 1024 * 1024;
/// Projects built this recently are kept over `build.gc.projects-max-size`.
const RECENT_PROJECT: Duration = Duration::from_secs(6 * 60 * 60);
/// The most free space a collection keeps on the disk, see [`min_free_space`].
const MAX_MIN_FREE_SPACE: u64 = 20 * 1024 * 1024 * 1024;
/// How long the target-dir directories of another Cargo must be left alone
/// before they are removed, so that a build running with it is not disturbed.
const FOREIGN_OUTPUTS_MAX_UNUSED: Duration = Duration::from_secs(60 * 60);
const DEFAULT_FREQUENCY: Duration = Duration::from_secs(60 * 60);
/// Shorter retry cooldown when GC left a build-dir over budget because
/// concurrent builds held locks on remaining units.
const RETRY_DELAY: Duration = Duration::from_secs(60);
/// Default incremental dirs kept per crate name, the most recently used first.
const DEFAULT_KEEP_INCREMENTAL: usize = 4;
const INCREMENTAL_GC_LOCK_SUFFIX: &str = ".gc-lock";

fn incremental_gc_lock_path(incremental_root: &Path, krate: &str) -> PathBuf {
    incremental_root.join(format!(".{krate}{INCREMENTAL_GC_LOCK_SUFFIX}"))
}

/// Acquires a shared lock outside `<incremental_root>/<crate>-<id>/` for the
/// duration of a `rustc` invocation so concurrent GC cannot race with a new
/// incremental session being created for `krate`.
pub(crate) fn lock_incremental_crate_shared(
    incremental_root: &Path,
    krate: &str,
) -> CargoResult<fs::File> {
    paths::create_dir_all(incremental_root)?;
    let lock_path = incremental_gc_lock_path(incremental_root, krate);
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)?;
    flock::lock_shared(&file)?;
    Ok(file)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum MaxSize {
    None,
    Bytes(u64),
    /// Twice the largest build within `max-unused`: bounded by the project's
    /// own size, with room for one more configuration (e.g. `test` or another
    /// worktree), and not shrunk by a small build such as a one-crate check.
    Auto,
}

#[derive(Debug, PartialEq)]
struct GcSettings {
    max_unused: Duration,
    max_size: MaxSize,
    /// Age limit for the shared build-dir and for whole idle projects.
    shared_max_unused: Duration,
    /// Limit for the shared build-dir; `Auto` is not used there.
    shared_max_size: MaxSize,
    /// Limit for the build-dirs of all other projects together; `Auto` is not
    /// used there.
    projects_max_size: MaxSize,
    /// `None` means never collect.
    frequency: Option<Duration>,
    /// Maximum incremental session dirs kept per crate name.
    keep_incremental: usize,
    /// Whether to clean stock Cargo target-dir subdirectories (`deps/`,
    /// `incremental/`, `build/`, `.fingerprint/`).
    clean_foreign_outputs: bool,
}

impl Default for GcSettings {
    fn default() -> Self {
        GcSettings {
            max_unused: DEFAULT_MAX_UNUSED,
            max_size: MaxSize::Auto,
            shared_max_unused: DEFAULT_SHARED_MAX_UNUSED,
            shared_max_size: MaxSize::Bytes(DEFAULT_SHARED_MAX_SIZE),
            projects_max_size: MaxSize::Bytes(DEFAULT_PROJECTS_MAX_SIZE),
            frequency: Some(DEFAULT_FREQUENCY),
            keep_incremental: DEFAULT_KEEP_INCREMENTAL,
            clean_foreign_outputs: false,
        }
    }
}

impl GcSettings {
    fn from_config(build_runner: &BuildRunner<'_, '_>) -> CargoResult<Option<GcSettings>> {
        let Some(cfg) = &build_runner.bcx.gctx.build_config()?.gc else {
            return Ok(Some(GcSettings::default()));
        };
        if cfg.enabled == Some(false) {
            return Ok(None);
        }
        let span = |key: &str, value: &str| {
            maybe_parse_time_span(value).ok_or_else(|| {
                anyhow::format_err!(
                    "config option `build.gc.{key}` expected a value of the form \
                     \"N seconds/minutes/days/weeks/months\", got: {value:?}"
                )
            })
        };
        let max_unused = match cfg.max_unused.as_deref() {
            None => DEFAULT_MAX_UNUSED,
            Some(s) => span("max-unused", s)?,
        };
        let max_size = match cfg.max_size.as_deref() {
            None | Some("auto") => MaxSize::Auto,
            Some("none") => MaxSize::None,
            Some(s) => MaxSize::Bytes(parse_human_size(s)?),
        };
        let shared_max_unused = match cfg.shared_max_unused.as_deref() {
            None => DEFAULT_SHARED_MAX_UNUSED,
            Some(s) => span("shared-max-unused", s)?,
        };
        let shared_max_size = match cfg.shared_max_size.as_deref() {
            None => MaxSize::Bytes(DEFAULT_SHARED_MAX_SIZE),
            Some("none") => MaxSize::None,
            Some(s) => MaxSize::Bytes(parse_human_size(s)?),
        };
        let projects_max_size = match cfg.projects_max_size.as_deref() {
            None => MaxSize::Bytes(DEFAULT_PROJECTS_MAX_SIZE),
            Some("none") => MaxSize::None,
            Some(s) => MaxSize::Bytes(parse_human_size(s)?),
        };
        let frequency = match cfg.frequency.as_deref() {
            None => Some(DEFAULT_FREQUENCY),
            Some("never") => None,
            Some("always") => Some(Duration::ZERO),
            Some(s) => Some(span("frequency", s)?),
        };
        let keep_incremental = cfg.keep_incremental.unwrap_or(DEFAULT_KEEP_INCREMENTAL);
        let clean_foreign_outputs = cfg.clean_foreign_outputs.unwrap_or(false);
        Ok(Some(GcSettings {
            max_unused,
            max_size,
            shared_max_unused,
            shared_max_size,
            projects_max_size,
            frequency,
            keep_incremental,
            clean_foreign_outputs,
        }))
    }
}

/// Runs after a successful build. Never fails the build: problems are
/// reported as warnings.
pub fn run(build_runner: &BuildRunner<'_, '_>, build_start: SystemTime) {
    if let Err(e) = run_inner(build_runner, build_start) {
        let _ = build_runner
            .bcx
            .gctx
            .shell()
            .warn(format!("failed to clean the build directory: {e:#}"));
    }
}

fn run_inner(build_runner: &BuildRunner<'_, '_>, build_start: SystemTime) -> CargoResult<()> {
    build_runner.lock_manager.release_gc_locks();
    let gctx = build_runner.bcx.gctx;
    if features::is_fork_defaults_disabled() {
        return Ok(());
    }
    let Some(settings) = GcSettings::from_config(build_runner)? else {
        return Ok(());
    };

    let now = FileTime::now();
    let files = build_runner.files();
    let mut live = HashSet::default();
    for unit in build_runner.bcx.unit_graph.keys() {
        let dir = files.build_unit_dir(unit);
        if live.insert(dir.clone()) && dir.is_dir() {
            touch(&dir.join(LAST_USE_FILE), now)?;
        }
    }

    let root = build_runner.bcx.ws.build_dir().into_path_unlocked();
    collect_superseded(build_runner, &live)?;
    record_variants(build_runner)?;
    let mut usage = DiskUsage::default();
    let live_bytes = live
        .iter()
        .filter(|d| d.starts_with(&root))
        .map(|d| usage.unit_artifacts(d))
        .sum::<CargoResult<u64>>()?;
    let largest_build = record_build_size(&root, live_bytes, settings.max_unused)?;

    let Some(frequency) = settings.frequency else {
        return Ok(());
    };
    let ws = build_runner.bcx.ws;
    // (dir, max-unused, max-size, max-unused of a superseded variant)
    let mut roots = vec![(root.clone(), settings.max_unused, settings.max_size, None)];
    let shared = files
        .layouts()
        .any(|l| l.shared_build_dir().is_some())
        .then(|| ws.shared_deps_dir())
        .flatten();
    if let Some(shared) = &shared {
        roots.push((
            shared.clone(),
            settings.shared_max_unused,
            settings.shared_max_size,
            Some(settings.max_unused),
        ));
    }

    let mut removed = Removed::default();
    for (dir, max_unused, max_size, superseded_max_unused) in roots {
        let marker = dir.join(LAST_GC_FILE);
        if age(mtime(&marker)) < frequency {
            continue;
        }
        let skipped_before = removed.skipped_in_use;
        removed.skipped_in_use = false;
        let over_budget = collect(
            &dir,
            &live,
            largest_build,
            FileTime::from_system_time(build_start),
            &GcSettings {
                max_unused,
                max_size,
                ..settings
            },
            superseded_max_unused,
            &mut removed,
        )?;
        let root_skipped = removed.skipped_in_use;
        removed.skipped_in_use |= skipped_before;
        if dir == root {
            collect_variants(&root, settings.shared_max_unused)?;
            let target_dir = ws.target_dir().into_path_unlocked();
            if settings.clean_foreign_outputs && !root.starts_with(&target_dir) {
                let active_target_locks: HashSet<PathBuf> = files
                    .layouts()
                    .flat_map(|l| l.held_target_locks().map(Path::to_path_buf))
                    .collect();
                collect_foreign_outputs(
                    &target_dir,
                    FOREIGN_OUTPUTS_MAX_UNUSED,
                    settings.max_unused,
                    &active_target_locks,
                    &mut removed,
                )?;
            }
        }
        // When this root is still over budget because concurrent builds held
        // locks on candidate units, backdate `.cargo-gc-last` so GC retries
        // after `RETRY_DELAY` instead of sleeping the full cooldown or
        // rescanning on every immediate command.
        if over_budget && root_skipped {
            let backdate = frequency.saturating_sub(RETRY_DELAY).as_secs() as i64;
            let retry_stamp = FileTime::from_unix_time(now.unix_seconds() - backdate, 0);
            touch(&marker, retry_stamp)?;
        } else {
            touch(&marker, now)?;
        }
        if Some(&dir) == shared.as_ref()
            && let Some(targets) = dir.parent()
        {
            collect_idle_projects(
                targets,
                &[root.as_path(), dir.as_path()],
                &settings,
                &mut removed,
            )?;
        }
    }

    if removed.count > 0 || removed.projects > 0 {
        let plural = |n: usize| if n == 1 { "" } else { "s" };
        let mut what = Vec::new();
        if removed.count > 0 {
            what.push(format!(
                "{} stale build unit{}",
                removed.count,
                plural(removed.count)
            ));
        }
        if removed.projects > 0 {
            what.push(format!(
                "{} idle project{}",
                removed.projects,
                plural(removed.projects)
            ));
        }
        gctx.shell().status(
            "Cleaned",
            format!(
                "{}, {:.1} freed (build.gc)",
                what.join(" and "),
                HumanBytes(removed.bytes)
            ),
        )?;
    }
    Ok(())
}

/// Removes the records of unit variants (see `shared_units`), and the lock
/// files of claims on them, that no build has used for `max_unused`. Each is a
/// few hundred bytes, and losing a record while its units are in use rebuilds
/// them, so they are kept longer than units.
fn collect_variants(root: &Path, max_unused: Duration) -> CargoResult<()> {
    let Ok(entries) = fs::read_dir(root.join(VARIANTS_DIR)) else {
        return Ok(());
    };
    for entry in entries {
        let path = entry?.path();
        if age(mtime(&path)) > max_unused {
            // Another Cargo may have removed it.
            let _ = fs::remove_file(&path);
        }
    }
    Ok(())
}

/// Removes the units the units of path packages in this build replace.
///
/// Units of path packages are keyed by the content of their files (see
/// `shared_units`), and every unit that depends on one by its hash, so an
/// edit puts the edited crate and everything that depends on it in new
/// directories. Each unit records its slot (its `-C metadata` and flags, which
/// edits do not change) and the checkouts that used it, so this removes the other units
/// in the same slot that no other checkout has used. Those of other worktrees
/// stay until they move on themselves, or the periodic collection ages them
/// out.
fn collect_superseded(
    build_runner: &BuildRunner<'_, '_>,
    live: &HashSet<PathBuf>,
) -> CargoResult<()> {
    let ws = build_runner.bcx.ws;
    let Some(checkout) = ws.shared_build_dir_root().map(shared_units::checkout_key) else {
        return Ok(());
    };
    let files = build_runner.files();
    let mut removed = Removed::default();
    for unit in build_runner.bcx.unit_graph.keys() {
        if unit.is_std || !unit.pkg.package_id().source_id().is_path() {
            continue;
        }
        let dir = files.build_unit_dir(unit);
        if !dir.is_dir() {
            continue;
        }
        // `RUSTFLAGS` change `unit_id` but not `-C metadata`: keep a unit per
        // set of flags, as Cargo does for other packages.
        let slot = crate::util::to_hex(crate::util::hash_u64((
            files.metadata(unit).c_metadata().to_string(),
            &unit.rustflags,
            &unit.rustdocflags,
            build_runner.bcx.extra_args_for(unit),
            build_runner.clippy_args(unit),
        )));
        if fs::read_to_string(dir.join(SLOT_FILE)).ok().as_deref() != Some(&slot) {
            paths::write(dir.join(SLOT_FILE), &slot)?;
        }
        let users_file = dir.join(USERS_FILE);
        let users = match fs::read_to_string(&users_file) {
            Ok(users) => users,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e.into()),
        };
        if !users.lines().any(|u| u == checkout) {
            paths::append(&users_file, format!("{checkout}\n").as_bytes())?;
        }
        let Some(pkg_dir) = dir.parent() else {
            continue;
        };
        for sibling in read_dirs(pkg_dir)? {
            if live.contains(&sibling)
                || fs::read_to_string(sibling.join(SLOT_FILE)).ok().as_deref() != Some(&slot)
            {
                continue;
            }
            // A second checkout may have finished building this unit
            // between enumeration and locking. Re-read ownership under lock.
            let ours = || {
                fs::read_to_string(sibling.join(SLOT_FILE)).ok().as_deref() == Some(&slot)
                    && used_only_by(&sibling, &checkout)
            };
            if ours() {
                remove_if(&sibling, Some(pkg_dir), &mut removed, ours)?;
            }
        }
    }
    debug!(
        "build.gc removed {} superseded units, {} bytes",
        removed.count, removed.bytes
    );
    if removed.count > 0 {
        for layout in files.layouts() {
            let incremental = layout.build_dir().incremental();
            collect_out_links(incremental.parent().expect("a profile's directory"));
        }
    }
    Ok(())
}

/// Missing, unreadable, empty and truncated records never prove ownership.
fn used_only_by(unit: &Path, checkout: &str) -> bool {
    fs::read_to_string(unit.join(USERS_FILE))
        .is_ok_and(|users| users.ends_with('\n') && users.lines().all(|u| u == checkout))
}

/// Writes [`VARIANT_FILE`] in every unit of this build that is in the shared
/// build-dir. `-C metadata` cannot serve: it hashes the dependencies too.
fn record_variants(build_runner: &BuildRunner<'_, '_>) -> CargoResult<()> {
    let Some(shared) = build_runner.bcx.ws.shared_deps_dir() else {
        return Ok(());
    };
    let files = build_runner.files();
    for unit in build_runner.bcx.unit_graph.keys() {
        let dir = files.build_unit_dir(unit);
        if !dir.starts_with(&shared) || !dir.is_dir() {
            continue;
        }
        // The settings and watched variables that give the unit a directory
        // of its own (see `compute_metadata`): units that differ in them
        // serve different workspaces and do not replace each other.
        let settings = fingerprint::unit_settings_hash(build_runner, unit)?;
        let env = if unit.mode.is_run_custom_build() {
            fingerprint::script_env_hash(&files.fingerprint_file_path(unit, ""))
        } else {
            0
        };
        let variant = crate::util::to_hex(crate::util::hash_u64((
            unit.pkg.name().as_str(),
            unit.pkg.package_id().source_id().is_git(),
            &unit.target,
            &unit.mode,
            &unit.kind,
            &unit.features,
            &unit.profile,
            &unit.rustflags,
            build_runner.bcx.extra_args_for(unit),
            &build_runner.bcx.rustc().verbose_version,
            settings,
            env,
        )));
        let file = dir.join(VARIANT_FILE);
        if fs::read_to_string(&file).ok().as_deref() != Some(&variant) {
            paths::write(&file, &variant)?;
        }
    }
    Ok(())
}

#[derive(Default)]
struct Removed {
    count: usize,
    /// Whole project build-dirs, see [`collect_idle_projects`].
    projects: usize,
    bytes: u64,
    /// Set when at least one candidate could not be removed because another
    /// Cargo held its lock.
    skipped_in_use: bool,
}

/// Something the collector may remove.
struct Candidate {
    path: PathBuf,
    last_use: FileTime,
    package: Option<PathBuf>,
    is_incremental: bool,
}

impl Candidate {
    fn new(path: PathBuf, last_use: FileTime) -> Candidate {
        Candidate {
            path,
            last_use,
            package: None,
            is_incremental: false,
        }
    }

    fn remove(&self, removed: &mut Removed) -> CargoResult<u64> {
        if self.is_incremental {
            remove_incremental(&self.path, removed)
        } else if self.package.is_none() && is_test_snapshot(&self.path) {
            remove_snapshot(&self.path, removed)
        } else {
            remove(&self.path, self.package.as_deref(), removed)
        }
    }

    fn incremental(path: PathBuf, last_use: FileTime) -> Candidate {
        Candidate {
            path,
            last_use,
            package: None,
            is_incremental: true,
        }
    }
}

/// Count hard links once across the whole measurement (including test
/// executables shared between unit outputs and snapshots). Like clean, use
/// logical bytes, not filesystem block counts.
#[derive(Default)]
struct DiskUsage {
    links: HashMap<FileId, HardLinks>,
}

struct HardLinks {
    in_tree: u64,
    on_disk: u64,
    bytes: u64,
}

impl DiskUsage {
    /// The budget counts an inode once within its roots. The freed-space
    /// report must also account for links *outside* those roots.
    fn reclaimable(&self, logical: u64) -> u64 {
        self.links
            .values()
            .filter(|links| links.in_tree < links.on_disk)
            .fold(logical, |n, links| n.saturating_sub(links.bytes))
    }

    /// Debit a measured inode only after its last in-budget link is gone.
    fn debit(&mut self, removed: Self, mut bytes: u64) -> u64 {
        for (id, links) in removed.links {
            if let Some(existing) = self.links.get_mut(&id) {
                existing.in_tree = existing.in_tree.saturating_sub(links.in_tree);
                if existing.in_tree != 0 {
                    bytes = bytes.saturating_sub(links.bytes);
                }
            }
        }
        bytes
    }

    fn tree(&mut self, dir: &Path, skip_incremental_at: Option<usize>) -> CargoResult<u64> {
        let mut bytes = 0;
        let entries = walkdir::WalkDir::new(dir)
            .follow_root_links(false)
            .into_iter()
            .filter_entry(|e| {
                Some(e.depth()) != skip_incremental_at || e.file_name() != "incremental"
            });
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e)
                    if e.io_error()
                        .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) =>
                {
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            if entry.file_type().is_file() {
                let meta = match fs::symlink_metadata(entry.path()) {
                    Ok(meta) => meta,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e.into()),
                };
                if let Some((id, nlink)) = FileId::new_with_link_count(&meta, entry.path())
                    && nlink > 1
                {
                    let links = self.links.entry(id).or_insert(HardLinks {
                        in_tree: 0,
                        on_disk: nlink,
                        bytes: meta.len(),
                    });
                    links.in_tree += 1;
                    if links.in_tree > 1 {
                        continue;
                    }
                }
                bytes += meta.len();
            }
        }
        Ok(bytes)
    }

    fn unit_artifacts(&mut self, unit: &Path) -> CargoResult<u64> {
        // Never exclude a build script output named `out/incremental`.
        self.tree(unit, Some(1))
    }

    fn profile(&mut self, profile: &Path, auto: bool) -> CargoResult<u64> {
        // build/<package>/<unit>/incremental is at depth three below build.
        let mut bytes = self.tree(&profile.join("build"), auto.then_some(3))?;
        for name in ["deps", ".fingerprint"] {
            bytes += self.tree(&profile.join(name), None)?;
        }
        if !auto {
            bytes += self.tree(&profile.join("incremental"), None)?;
        }
        Ok(bytes)
    }
}

fn incremental_dirs(parent: &Path) -> CargoResult<Vec<PathBuf>> {
    let root = parent.join("incremental");
    if root.is_symlink() {
        return Ok(Vec::new());
    }
    read_dirs(&root)
}

/// Collects one workspace's build-dir, all its targets and profiles together.
/// Returns `true` if the build-dir is still larger than `max_size` after
/// eviction.
fn collect(
    root: &Path,
    live: &HashSet<PathBuf>,
    largest_build: u64,
    build_start: FileTime,
    settings: &GcSettings,
    superseded_max_unused: Option<Duration>,
    removed: &mut Removed,
) -> CargoResult<bool> {
    let profiles = profile_dirs(root)?;
    let mut candidates = Vec::new();
    for profile in &profiles {
        let mut incremental_dirs_in_profile = incremental_dirs(profile)?;
        for pkg in read_dirs(&profile.join("build"))? {
            if is_legacy_unit_dir(&pkg) {
                candidates.push(Candidate {
                    path: pkg.clone(),
                    last_use: mtime(&pkg),
                    package: Some(pkg.clone()),
                    is_incremental: false,
                });
                continue;
            }
            let mut units = Vec::new();
            for unit in read_dirs(&pkg)? {
                // Checkout-local units keep incremental sessions inside
                // their unit. Budget them even when the artifact is live.
                incremental_dirs_in_profile.extend(incremental_dirs(&unit)?);
                let last_use =
                    mtime(&unit.join(LAST_USE_FILE)).max(mtime(&unit.join("fingerprint")));
                units.push((unit, last_use));
            }
            if let Some(max_unused) = superseded_max_unused {
                remove_superseded_variants(&mut units, Some(&pkg), live, max_unused, removed)?;
            }
            candidates.extend(
                units
                    .into_iter()
                    .filter(|(unit, _)| !live.contains(unit))
                    .map(|(unit, last_use)| Candidate {
                        path: unit,
                        last_use,
                        package: Some(pkg.clone()),
                        is_incremental: false,
                    }),
            );
        }
        // rustc names these after the crate's `StableCrateId`, which Cargo does
        // not know, so they are aged by when rustc last wrote a session into
        // them. Anything written during this build belongs to it.
        let mut incremental = incremental_dirs_in_profile
            .into_iter()
            .map(|dir| {
                let last_use = newest_child_mtime(&dir);
                (dir, last_use)
            })
            .collect::<Vec<_>>();
        incremental.sort_by(|(a, a_use), (b, b_use)| {
            crate_name(a).cmp(crate_name(b)).then(b_use.cmp(a_use))
        });
        let mut kept_for_crate = 0usize;
        let mut last_crate: Option<&str> = None;
        for (dir, last_use) in &incremental {
            collect_abandoned_sessions(dir, removed)?;
            let name = crate_name(dir);
            if last_crate != Some(name) {
                last_crate = Some(name);
                kept_for_crate = 0;
            }
            if *last_use >= build_start {
                kept_for_crate += 1;
                continue;
            }
            if kept_for_crate >= settings.keep_incremental {
                remove_incremental(dir, removed)?;
            } else {
                kept_for_crate += 1;
                candidates.push(Candidate::incremental(dir.clone(), *last_use));
            }
        }
        for name in ["deps", ".fingerprint"] {
            let dir = profile.join(name);
            if dir.is_dir() {
                candidates.push(Candidate::new(dir.clone(), mtime(&dir)));
            }
        }
    }

    // `CARGO_TARGET_TMPDIR`: tests write there and nothing else cleans it.
    let tmp = root.join("tmp");
    temporary_candidates(root, settings.max_unused, &mut candidates, removed)?;

    candidates.sort_by_key(|c| c.last_use);
    let mut kept = Vec::with_capacity(candidates.len());
    for c in candidates {
        if age(c.last_use) > settings.max_unused {
            c.remove(removed)?;
        } else {
            kept.push(c);
        }
    }

    // Auto compares artifacts only, using exactly the same exclusions as
    // the recorded live graph. An explicit limit covers both incremental
    // layouts as well. Prefer evicting stale units to hot incremental data.
    let mut over_budget = false;
    let budget = match settings.max_size {
        MaxSize::None => None,
        MaxSize::Auto => Some(largest_build.saturating_mul(2)),
        MaxSize::Bytes(bytes) => Some(bytes),
    };
    if let Some(max_size) = budget {
        let auto = settings.max_size == MaxSize::Auto;
        let mut usage = DiskUsage::default();
        let mut total = usage.tree(&tmp, None)? + usage.tree(&root.join(TEST_STAGING), None)?;
        for profile in &profiles {
            total += usage.profile(profile, auto)?;
        }
        debug!(
            "build-dir {} is {total} bytes (limit {max_size})",
            root.display()
        );
        usage.links.retain(|_, links| links.in_tree > 1);
        kept.sort_by_key(|c| (c.is_incremental, c.last_use));
        for c in kept {
            if total <= max_size || (auto && c.is_incremental) {
                break;
            }
            // Reproduce the budget's scope for this candidate. In Auto
            // mode an embedded incremental cache earns no artifact credit.
            let mut candidate = DiskUsage::default();
            let charged = if auto && c.package.is_some() && c.path.join("incremental").is_dir() {
                candidate.unit_artifacts(&c.path)?
            } else if !usage.links.is_empty() {
                candidate.tree(&c.path, None)?
            } else {
                u64::MAX
            };
            let deleted = c.remove(removed)?;
            if deleted > 0 {
                total = total.saturating_sub(usage.debit(candidate, deleted.min(charged)));
            }
        }
        over_budget = total > max_size;
    }

    // Clean up orphaned per-unit GC lock files and drop empty package dirs.
    for profile in &profiles {
        collect_out_links(profile);
        for pkg in read_dirs(&profile.join("build"))? {
            cleanup_orphan_gc_locks(&pkg);
            drop_empty_package(&pkg)?;
        }
    }
    Ok(over_budget)
}

/// Removes orphaned per-unit `.<hash>.gc-lock` files (whose unit directory is
/// already gone) and stale package-level `.cargo-gc-lock` files when unlocked.
fn cleanup_orphan_gc_locks(pkg: &Path) {
    let Ok(entries) = fs::read_dir(pkg) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !is_gc_lock_file(&name) || name == GC_LOCK_FILE {
            continue;
        }
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let unit_name = name_str
            .strip_prefix('.')
            .and_then(|s| s.strip_suffix(".gc-lock"));
        if unit_name.is_some_and(|u| pkg.join(u).exists()) {
            continue;
        }
        let lock_path = entry.path();
        if let Ok(file) = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
        {
            if flock::try_lock_exclusive(&file).is_ok()
                && super::locking::is_current_lock(&file, &lock_path)
                && unit_name.is_none_or(|u| !pkg.join(u).exists())
            {
                let _ = fs::remove_file(&lock_path);
            }
        }
    }
}

/// Removes `build/<pkg>/` and its lock when no unit is left in it and no
/// builder holds the lock. Another Cargo may remove or refill the package at
/// any moment: that is a reason to skip it, never to fail the run. A builder
/// waiting on the removed lock file locks the new one (see
/// `locking::open_current_lock`).
fn drop_empty_package(pkg: &Path) -> CargoResult<()> {
    let file = match fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(pkg.join(GC_LOCK_FILE))
    {
        Ok(file) => file,
        Err(e) => {
            debug!("build.gc skipping {}: {e}", pkg.display());
            return Ok(());
        }
    };
    drop_empty_package_with_file(pkg, file)
}

fn drop_empty_package_with_file(pkg: &Path, file: fs::File) -> CargoResult<()> {
    match flock::try_lock_exclusive(&file) {
        Ok(()) => {
            if !super::locking::is_current_lock(&file, &pkg.join(GC_LOCK_FILE)) {
                return Ok(());
            }
            if has_package_content(pkg).is_ok_and(|content| !content) {
                for result in [fs::remove_file(pkg.join(GC_LOCK_FILE)), fs::remove_dir(pkg)] {
                    if let Err(e) = result {
                        use std::io::ErrorKind::{DirectoryNotEmpty, NotFound};
                        if !matches!(e.kind(), NotFound | DirectoryNotEmpty) {
                            return Err(e.into());
                        }
                        debug!("build.gc skipping {}: {e}", pkg.display());
                        break;
                    }
                }
            }
            Ok(())
        }
        Err(fs::TryLockError::WouldBlock) => Ok(()),
        Err(fs::TryLockError::Error(e)) => Err(e.into()),
    }
}

/// How deep [`tmp_candidates`] looks into `tmp/`. A test suite usually keeps
/// one directory per test a few levels down (Cargo's own:
/// `tmp/cit/testsuite/<module>/<test>`), and only some of them run again.
const TMP_DEPTH: usize = 4;

/// The parent owns snapshot.lock. Its death can leave a test child alive.
/// Start the grace period on the first *unlocked observation*, even when
/// the test started days ago. A marker survives separate Cargo invocations.
const SNAPSHOT_GRACE: Duration = Duration::from_secs(60 * 60);
const ORPHAN_MARKER: &str = ".cargo-gc-orphaned";
pub(super) const TEST_STAGING: &str = ".cargo-test-staging";

fn is_test_snapshot(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.starts_with(".cargo-test-run-"))
}

/// Check the lock both when scanning and at removal. Never treat an I/O
/// error or a changed lock identity as evidence of an abandoned snapshot.
fn expired_snapshot_lock(path: &Path, removed: &mut Removed) -> CargoResult<Option<fs::File>> {
    let lock = path.join("snapshot.lock");
    let marker = path.join(ORPHAN_MARKER);
    let file = match fs::symlink_metadata(&lock) {
        Ok(meta) if meta.is_file() => fs::OpenOptions::new().read(true).write(true).open(&lock)?,
        // An interruption between tempdir creation and opening snapshot.lock
        // can only leave an uninitialized staging directory. Never invent a
        // missing lock for a published test.
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                && path
                    .parent()
                    .and_then(Path::file_name)
                    .is_some_and(|n| n == TEST_STAGING)
                && fs::metadata(path)?
                    .modified()?
                    .elapsed()
                    .unwrap_or_default()
                    >= SNAPSHOT_GRACE
                && fs::read_dir(path)?.next().is_none() =>
        {
            fs::File::create_new(&lock)?
        }
        _ => return Ok(None),
    };
    match flock::try_lock_exclusive(&file) {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => {
            // A new holder invalidates any previous observation. A competing
            // collector can at worst postpone reclamation by another grace.
            let _ = fs::remove_file(&marker);
            removed.skipped_in_use = true;
            return Ok(None);
        }
        Err(fs::TryLockError::Error(e)) => return Err(e.into()),
    }
    if !super::locking::is_current_lock(&file, &lock) {
        return Ok(None);
    }
    match fs::symlink_metadata(&marker) {
        Ok(meta)
            if meta.is_file()
                && meta.modified()?.elapsed().unwrap_or_default() >= SNAPSHOT_GRACE =>
        {
            Ok(Some(file))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            fs::File::create_new(marker)?;
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Apply one policy to published snapshots and to staging (which can also
/// host a running test if the publication rename failed).
fn snapshot_dirs(root: &Path) -> CargoResult<Vec<PathBuf>> {
    let mut snapshots = Vec::new();
    for name in ["tmp", TEST_STAGING] {
        let parent = root.join(name);
        if parent.is_symlink() {
            continue;
        }
        snapshots.extend(
            read_dirs(&parent)?
                .into_iter()
                .filter(|p| is_test_snapshot(p)),
        );
    }
    Ok(snapshots)
}

fn temporary_candidates(
    root: &Path,
    max_unused: Duration,
    candidates: &mut Vec<Candidate>,
    removed: &mut Removed,
) -> CargoResult<()> {
    for path in snapshot_dirs(root)? {
        match expired_snapshot_lock(&path, removed) {
            Ok(Some(lock)) => {
                // This file predates the GC marker, which must not reset
                // max-unused or reorder old snapshots in the LRU.
                let last_use = FileTime::from_last_modification_time(&lock.metadata()?);
                candidates.push(Candidate::new(path, last_use));
            }
            Ok(None) => {}
            Err(e) => debug!("build.gc skipping snapshot {}: {e}", path.display()),
        }
    }
    let tmp = root.join("tmp");
    if !tmp.is_symlink() {
        tmp_candidates(&tmp, TMP_DEPTH, max_unused, candidates)?;
    }
    Ok(())
}

/// Move the whole snapshot out of the test's namespace under its original
/// lock. An interrupted deletion leaves an ordinary, collectible tmp entry.
fn remove_snapshot(path: &Path, removed: &mut Removed) -> CargoResult<u64> {
    let Some(file) = expired_snapshot_lock(path, removed)? else {
        return Ok(0);
    };
    let tmp = path.parent().unwrap().parent().unwrap().join("tmp");
    paths::create_dir_all(&tmp)?;
    if tmp.is_symlink() {
        return Ok(0);
    }
    let trash = tempfile::Builder::new()
        .prefix(".cargo-test-trash-")
        .tempdir_in(tmp)?;
    let target = trash.path().join("snapshot");
    if let Err(e) = fs::rename(path, &target) {
        debug!("build.gc skipping snapshot {}: {e}", path.display());
        return Ok(0);
    }
    drop(file);
    let mut usage = DiskUsage::default();
    let size = usage.tree(&target, None)?;
    trash.close()?;
    if size > 0 {
        removed.count += 1;
        removed.bytes += usage.reclaimable(size);
    }
    Ok(size)
}

/// Adds the directories in `dir` that nothing was written to for
/// `max_unused`; looks into the others, `depth` levels at most. Files are
/// left alone: a directory holding only stale files goes as a whole.
fn tmp_candidates(
    dir: &Path,
    depth: usize,
    max_unused: Duration,
    candidates: &mut Vec<Candidate>,
) -> CargoResult<()> {
    for entry in read_dirs(dir)? {
        if is_test_snapshot(&entry) {
            // Snapshots are considered as a whole by temporary_candidates.
            continue;
        }
        let last_use = newest_mtime_within(&entry, max_unused);
        if age(last_use) > max_unused {
            candidates.push(Candidate::new(entry, last_use));
        } else if depth > 1 {
            tmp_candidates(&entry, depth - 1, max_unused, candidates)?;
        }
    }
    Ok(())
}

/// Removes the units of one package (`build/<pkg>/`) that a newer unit of the
/// same variant ([`VARIANT_FILE`]) has replaced and that no build has used for
/// `max_unused`, and drops them from `units`.
fn remove_superseded_variants(
    units: &mut Vec<(PathBuf, FileTime)>,
    package: Option<&Path>,
    live: &HashSet<PathBuf>,
    max_unused: Duration,
    removed: &mut Removed,
) -> CargoResult<()> {
    if units.len() < 2 {
        return Ok(());
    }
    let mut newest: cargo_util::collections::HashMap<String, FileTime> = Default::default();
    let variants: Vec<Option<String>> = units
        .iter()
        .map(|(unit, last_use)| {
            let variant = fs::read_to_string(unit.join(VARIANT_FILE)).ok()?;
            let use_ = if live.contains(unit) {
                FileTime::now()
            } else {
                *last_use
            };
            let entry = newest.entry(variant.clone()).or_insert(use_);
            *entry = (*entry).max(use_);
            Some(variant)
        })
        .collect();
    let mut kept = Vec::with_capacity(units.len());
    for ((unit, last_use), variant) in units.drain(..).zip(variants) {
        let superseded = variant.is_some_and(|v| newest[&v] > last_use)
            && !live.contains(&unit)
            && age(last_use) > max_unused;
        if superseded && remove(&unit, package, removed)? > 0 {
            continue;
        }
        if unit.exists() {
            kept.push((unit, last_use));
        }
    }
    *units = kept;
    Ok(())
}

/// Removes the outputs Cargo linked into the target-dir
/// (`[<target>/]<profile>/[examples/]`) that no build unit holds any more and
/// that have not changed for `max_unused`, with their dep-info files.
///
/// Outputs are hard links to a unit's files, so one with a single link is all
/// that is left of a unit the collector removed. Where Cargo had to copy
/// instead (another file system), every output has a single link; a build
/// links those it still needs again.
fn collect_orphan_outputs(
    profile: &Path,
    max_unused: Duration,
    removed: &mut Removed,
) -> CargoResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        for dir in [profile.to_path_buf(), profile.join("examples")] {
            if dir.is_symlink() {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if !meta.is_file()
                    || meta.nlink() != 1
                    || path.extension().is_some_and(|e| e == "d")
                    || age(FileTime::from_last_modification_time(&meta)) <= max_unused
                {
                    continue;
                }
                // Only what Cargo put there: an output has its dep-info.
                let Some(stem) = path.file_stem() else {
                    continue;
                };
                let dep_info = dir.join(stem).with_extension("d");
                if !dep_info.is_file() {
                    continue;
                }
                debug!("build.gc removing orphan output {}", path.display());
                paths::remove_file(&path)?;
                removed.count += 1;
                removed.bytes += meta.len();
                let _ = fs::remove_file(&dep_info);
            }
        }
    }
    #[cfg(not(unix))]
    let _ = (profile, max_unused, removed);
    Ok(())
}

/// Removes what a Cargo that builds in the target-dir itself (the rustup
/// proxy's, or this one with its defaults turned off) left in
/// `[<target>/]<profile>/`: `deps/`, `incremental/`, `build/` and
/// `.fingerprint/`. This Cargo keeps its build units in the build-dir and
/// only links outputs into the target-dir, so it never uses them. Only
/// directories nothing has written to for `max_unused` go.
fn collect_foreign_outputs(
    target_dir: &Path,
    max_unused: Duration,
    orphan_max_unused: Duration,
    active_target_locks: &HashSet<PathBuf>,
    removed: &mut Removed,
) -> CargoResult<()> {
    let mut profiles = Vec::new();
    for dir in read_dirs(target_dir)? {
        if dir.join(".cargo-lock").is_file() {
            profiles.push(dir);
        } else {
            profiles.extend(
                read_dirs(&dir)?
                    .into_iter()
                    .filter(|d| d.join(".cargo-lock").is_file()),
            );
        }
    }
    for profile in profiles {
        let mut _locks = Vec::new();
        // Acquire exclusive locks on the target profile's build/artifact locks
        // (and `.cargo-lock` when not already held shared by this Cargo) so we
        // never delete directories used by a concurrent stock/isolated Cargo.
        let build_lock_path = profile.join(".cargo-build-lock");
        let build_lock = match fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&build_lock_path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        match flock::try_lock_exclusive(&build_lock) {
            Ok(()) => _locks.push(build_lock),
            Err(fs::TryLockError::WouldBlock) => {
                debug!(
                    "build.gc skipping foreign outputs in {}: build lock in use",
                    profile.display()
                );
                continue;
            }
            Err(fs::TryLockError::Error(e)) => return Err(e.into()),
        }
        let mut busy = false;
        for lock_name in [".cargo-artifact-lock", ".cargo-lock"] {
            let lock_path = profile.join(lock_name);
            if active_target_locks.contains(&lock_path) {
                continue;
            }
            let file = match fs::File::open(&lock_path) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    debug!(
                        "build.gc skipping foreign outputs in {}: cannot open {}: {e}",
                        profile.display(),
                        lock_path.display()
                    );
                    busy = true;
                    break;
                }
            };
            match flock::try_lock_exclusive(&file) {
                Ok(()) => _locks.push(file),
                Err(fs::TryLockError::WouldBlock) => {
                    debug!(
                        "build.gc skipping foreign outputs in {}: {} in use",
                        profile.display(),
                        lock_name
                    );
                    busy = true;
                    break;
                }
                Err(fs::TryLockError::Error(e)) => return Err(e.into()),
            }
        }
        if busy {
            continue;
        }
        // A single link plus a .d file does not prove fork ownership.
        // Only clean these under the same explicit opt-in and profile locks.
        collect_orphan_outputs(&profile, orphan_max_unused, removed)?;
        for name in ["deps", "incremental", "build", ".fingerprint"] {
            let dir = profile.join(name);
            if !dir.is_dir() || age(newest_mtime_within(&dir, max_unused)) <= max_unused {
                continue;
            }
            let mut usage = DiskUsage::default();
            let size = usage.tree(&dir, None)?;
            debug!("build.gc removing foreign outputs {}", dir.display());
            paths::remove_dir_all(&dir)?;
            removed.count += 1;
            removed.bytes += usage.reclaimable(size);
        }
    }
    Ok(())
}

/// Collects the build-dirs in `targets` (`{cargo-cache-home}/targets/`)
/// other than `keep`, see the module docs. Only directories Cargo created
/// (with a `CACHEDIR.TAG`) are considered, and a project a running build has
/// locked is never removed whole.
fn collect_idle_projects(
    targets: &Path,
    keep: &[&Path],
    settings: &GcSettings,
    removed: &mut Removed,
) -> CargoResult<()> {
    let mut projects = Vec::new();
    for dir in read_dirs(targets)? {
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
        // Left over from a removal that was interrupted.
        if name.starts_with('.') && name.contains(REMOVING_SUFFIX) {
            let _ = paths::remove_dir_all(&dir);
            continue;
        }
        if name.starts_with('.')
            || keep.iter().any(|k| *k == dir)
            || !dir.join("CACHEDIR.TAG").is_file()
        {
            continue;
        }
        let idle = age(last_project_use(&dir)?);
        if idle > settings.shared_max_unused {
            remove_project(targets, &dir, Some(settings.shared_max_unused), removed)?;
            continue;
        }
        if idle > settings.max_unused {
            try_strip_idle_project(&dir, settings.max_unused, removed)?;
        }
        projects.push((dir, idle));
    }

    let MaxSize::Bytes(max_size) = settings.projects_max_size else {
        return Ok(());
    };
    let mut sized = projects
        .into_iter()
        .map(|(dir, idle)| {
            let size = project_size(&dir);
            (dir, idle, size)
        })
        .collect::<Vec<_>>();
    // Least recently built first.
    sized.sort_by(|a, b| b.1.cmp(&a.1));
    let total: u64 = sized.iter().map(|(_, _, size)| size).sum();
    let short_of_free = disk_space(targets)
        .map(|(free, size)| min_free_space(size).saturating_sub(free))
        .unwrap_or(0);
    debug!(
        "project build-dirs are {total} bytes (limit {max_size}), \
         disk short of {short_of_free} free bytes"
    );
    evict_projects(targets, sized, total, max_size, short_of_free, removed)
}

/// Removes whole projects, `sized` least recently built first, see
/// [`collect_idle_projects`].
fn evict_projects(
    targets: &Path,
    sized: Vec<(PathBuf, Duration, u64)>,
    mut total: u64,
    max_size: u64,
    short_of_free: u64,
    removed: &mut Removed,
) -> CargoResult<()> {
    // Over the limit: projects built recently stay, so that switching between
    // more projects than fit does not rebuild them over and over.
    let before = removed.bytes;
    let mut left = Vec::with_capacity(sized.len());
    for (dir, idle, size) in sized {
        if total > max_size
            && idle > RECENT_PROJECT
            && remove_project(targets, &dir, Some(RECENT_PROJECT), removed)?
        {
            total = total.saturating_sub(size);
        } else {
            left.push(dir);
        }
    }
    // A nearly full disk fails every build: then any project not being built
    // goes, least recently built first.
    for dir in left {
        if removed.bytes - before >= short_of_free {
            break;
        }
        remove_project(targets, &dir, None, removed)?;
    }
    Ok(())
}

/// The size of a project's build-dir, cached in [`SIZE_CACHE_FILE`]: a
/// project no build has used since it was measured has not grown, so the
/// projects of a machine with many of them are not walked every time.
fn project_size(dir: &Path) -> u64 {
    let cache = dir.join(SIZE_CACHE_FILE);
    // Without `.cargo-gc-sizes` the last use comes from the directories, which
    // writing the cache would change.
    let cacheable = dir.join(BUILD_SIZES_FILE).is_file();
    if cacheable
        && let Ok(last_use) = last_project_use(dir)
        && mtime(&cache) > last_use
        && let Some(size) = fs::read_to_string(&cache)
            .ok()
            .and_then(|s| s.trim().parse().ok())
    {
        return size;
    }
    let size = build_dir_size(dir);
    if cacheable {
        let _ = fs::write(&cache, size.to_string());
    }
    size
}

/// The free space a collection keeps on the disk of the build-dirs: 5% of
/// it, at most [`MAX_MIN_FREE_SPACE`].
fn min_free_space(disk_size: u64) -> u64 {
    (disk_size / 20).min(MAX_MIN_FREE_SPACE)
}

/// `(available, total)` bytes of the file system holding `path`.
#[cfg(unix)]
fn disk_space(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is NUL-terminated and `stat` is written on success.
    if unsafe { libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: `statvfs` succeeded.
    let stat = unsafe { stat.assume_init() };
    let block = stat.f_frsize as u64;
    Some((stat.f_bavail as u64 * block, stat.f_blocks as u64 * block))
}

#[cfg(windows)]
fn disk_space(path: &Path) -> Option<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let (mut available, mut total) = (0u64, 0u64);
    // SAFETY: `wide` is NUL-terminated; the out pointers are valid or null.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            &mut total,
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some((available, total))
}

#[cfg(not(any(unix, windows)))]
fn disk_space(_path: &Path) -> Option<(u64, u64)> {
    None
}

struct ProjectGcLocks {
    /// External sibling lock `<targets>/.<name>.project-lock`; kept held even
    /// when internal handles inside `dir` must be dropped for Windows rename.
    _project: Option<fs::File>,
    /// Legacy/internal lock files inside `dir` (`.cargo-checkout-lock-*` and
    /// `<profile>/.cargo-build-lock`).
    internal: Vec<fs::File>,
}

/// Tries to take non-blocking exclusive locks on the sibling project lock
/// (`<targets>/.<name>.project-lock`) as well as any existing checkout lock
/// (`.cargo-checkout-lock-*`) and profile build lock (`<profile>/.cargo-build-lock`)
/// in `dir`. Returns `Ok(None)` if the project disappeared, any lock is in use,
/// or a lock file cannot be opened safely.
fn try_lock_project_exclusive(dir: &Path) -> CargoResult<Option<ProjectGcLocks>> {
    let mut project_lock = None;
    if let Some(proj_lock) = project_lock_path(dir) {
        let file = match fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&proj_lock)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                debug!(
                    "build.gc skipping {}: cannot open project lock {}: {e}",
                    dir.display(),
                    proj_lock.display()
                );
                return Ok(None);
            }
        };
        match flock::try_lock_exclusive(&file) {
            Ok(()) => project_lock = Some(file),
            Err(fs::TryLockError::WouldBlock) => {
                debug!("build.gc skipping {}: project lock in use", dir.display());
                return Ok(None);
            }
            Err(fs::TryLockError::Error(e)) => return Err(e.into()),
        }
    }
    let mut internal = Vec::new();
    let mut lock_files = Vec::new();
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    for entry in entries {
        let path = entry?.path();
        let is_checkout_lock = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with(".cargo-checkout-lock-"));
        if is_checkout_lock {
            lock_files.push(path);
        }
    }
    for profile in profile_dirs(dir)? {
        lock_files.push(profile.join(".cargo-build-lock"));
    }
    for path in lock_files {
        let file = match fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                debug!(
                    "build.gc skipping {}: cannot open {}: {e}",
                    dir.display(),
                    path.display()
                );
                return Ok(None);
            }
        };
        match flock::try_lock_exclusive(&file) {
            Ok(()) => internal.push(file),
            Err(fs::TryLockError::WouldBlock) => {
                debug!("build.gc skipping {}: in use", dir.display());
                return Ok(None);
            }
            Err(fs::TryLockError::Error(e)) => return Err(e.into()),
        }
    }
    Ok(Some(ProjectGcLocks {
        _project: project_lock,
        internal,
    }))
}

/// Locks `dir` exclusively, re-verifies it is still idle beyond `max_unused`,
/// and strips its incremental and stale `tmp/` directories.
fn try_strip_idle_project(
    dir: &Path,
    max_unused: Duration,
    removed: &mut Removed,
) -> CargoResult<()> {
    let Some(_locks) = try_lock_project_exclusive(dir)? else {
        return Ok(());
    };
    if age(last_project_use(dir)?) <= max_unused {
        return Ok(());
    }
    strip_idle_project_locked(dir, max_unused, removed)
}

/// Removes what only the next edit of an idle project would use: its
/// incremental dirs, and `tmp/` entries unused for `max_unused`. Its build
/// units stay, so building it again as it was rebuilds nothing.
#[cfg(test)]
fn strip_idle_project(dir: &Path, max_unused: Duration, removed: &mut Removed) -> CargoResult<()> {
    let Some(_locks) = try_lock_project_exclusive(dir)? else {
        return Ok(());
    };
    strip_idle_project_locked(dir, max_unused, removed)
}

fn strip_idle_project_locked(
    dir: &Path,
    max_unused: Duration,
    removed: &mut Removed,
) -> CargoResult<()> {
    let before = removed.count;
    for profile in profile_dirs(dir)? {
        for incremental in incremental_dirs(&profile)? {
            remove_incremental(&incremental, removed)?;
        }
        for pkg in read_dirs(&profile.join("build"))? {
            if !is_legacy_unit_dir(&pkg) {
                for unit in read_dirs(&pkg)? {
                    for incremental in incremental_dirs(&unit)? {
                        remove_incremental(&incremental, removed)?;
                    }
                }
            }
        }
    }
    let mut stale = Vec::new();
    temporary_candidates(dir, max_unused, &mut stale, removed)?;
    for c in stale {
        if age(c.last_use) > max_unused {
            c.remove(removed)?;
        }
    }
    if removed.count != before {
        let _ = fs::remove_file(dir.join(SIZE_CACHE_FILE));
    }
    Ok(())
}

const REMOVING_SUFFIX: &str = ".removing-";

/// When a build last used a project's build-dir. Every successful build
/// rewrites `.cargo-gc-sizes`, and only a build does: collecting the project
/// from another one changes the directories, not this file. Older build-dirs
/// only have `.cargo-gc-last` and the directories a build creates entries in.
fn last_project_use(dir: &Path) -> CargoResult<FileTime> {
    let sizes = dir.join(BUILD_SIZES_FILE);
    if sizes.is_file() {
        return Ok(mtime(&sizes).max(mtime(&dir.join(LAST_GC_FILE))));
    }
    let mut last = newest_child_mtime(dir);
    for profile in profile_dirs(dir)? {
        last = last.max(newest_child_mtime(&profile));
    }
    Ok(last)
}

/// Removes a whole project build-dir unless a build holds one of its
/// `<profile>/.cargo-build-lock` or its `.cargo-checkout-lock-*`, which a
/// build takes before any profile lock. It is first renamed away so that a
/// build starting meanwhile gets a fresh, empty directory.
fn remove_project(
    targets: &Path,
    dir: &Path,
    min_idle: Option<Duration>,
    removed: &mut Removed,
) -> CargoResult<bool> {
    let Some(mut locks) = try_lock_project_exclusive(dir)? else {
        return Ok(false);
    };
    // A build may have finished since the scan. Only the emergency
    // low-disk eviction pass intentionally ignores recency.
    if let Some(min_idle) = min_idle
        && age(last_project_use(dir)?) <= min_idle
    {
        return Ok(false);
    }
    // Whole-project eviction, including low-disk eviction, must not
    // bypass snapshot grace. Keep all guards through the atomic rename.
    let mut snapshot_locks = Vec::new();
    let mut protected = false;
    for path in snapshot_dirs(dir)? {
        match expired_snapshot_lock(&path, removed) {
            Ok(Some(lock)) => snapshot_locks.push(lock),
            _ => protected = true,
        }
    }
    if protected {
        return Ok(false);
    }
    let mut usage = DiskUsage::default();
    let size = usage.tree(dir, None)?;
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let trash = targets.join(format!(".{name}{REMOVING_SUFFIX}{}", std::process::id()));
    debug!("build.gc removing idle project {}", dir.display());
    // Windows cannot rename a directory with open files inside it: drop only
    // the internal lock handles while keeping the external `.project-lock` held.
    let renamed = fs::rename(dir, &trash).or_else(|_| {
        locks.internal.clear();
        fs::rename(dir, &trash)
    });
    if let Err(e) = renamed {
        debug!("build.gc skipping {}: {e}", dir.display());
        return Ok(false);
    }
    drop(snapshot_locks);
    drop(locks);
    paths::remove_dir_all(&trash)?;
    removed.projects += 1;
    removed.bytes += usage.reclaimable(size);
    Ok(true)
}

/// Records what this build used and returns the largest build recorded
/// within `window`, this one included.
fn record_build_size(root: &Path, bytes: u64, window: Duration) -> CargoResult<u64> {
    let path = root.join(BUILD_SIZES_FILE);
    // Atomic replacement changes the data file's inode. Serialize the
    // entire read-modify-write on a stable sibling across worktrees.
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path.with_added_extension("lock"))?;
    flock::lock_exclusive(&lock)?;
    let previous = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    let mut sizes = previous
        .lines()
        .filter_map(|line| {
            let (time, bytes) = line.split_once(' ')?;
            Some((time.parse::<u64>().ok()?, bytes.parse::<u64>().ok()?))
        })
        .filter(|(time, _)| now.saturating_sub(*time) <= window.as_secs())
        .collect::<Vec<_>>();
    sizes.push((now, bytes));
    let contents = sizes
        .iter()
        .map(|(time, bytes)| format!("{time} {bytes}\n"))
        .collect::<String>();
    paths::write_atomic(&path, contents)?;
    Ok(sizes.iter().map(|(_, bytes)| *bytes).max().unwrap_or(0))
}

/// The `[<target>]/<profile>/` directories of a build-dir.
fn profile_dirs(root: &Path) -> CargoResult<Vec<PathBuf>> {
    let is_profile = |dir: &Path| {
        ["build", "incremental", "deps", ".fingerprint"]
            .iter()
            .any(|name| dir.join(name).is_dir())
    };
    let mut profiles = Vec::new();
    for dir in read_dirs(root)? {
        if dir == root.join("tmp") || dir == root.join(TEST_STAGING) {
            continue;
        }
        if is_profile(&dir) {
            profiles.push(dir);
        } else {
            profiles.extend(read_dirs(&dir)?.into_iter().filter(|d| is_profile(d)));
        }
    }
    Ok(profiles)
}

/// Removes an incremental directory `<profile>/incremental/<crate>-<id>/`
/// while holding an exclusive lock on the sibling `<profile>/incremental/.<crate>.gc-lock`
/// file so no concurrent `rustc` can start a new session in it mid-removal.
/// The `.gc-lock` file itself is kept so lock inodes stay stable.
fn remove_incremental(dir: &Path, removed: &mut Removed) -> CargoResult<u64> {
    let Some(_inc_lock) = try_lock_incremental(dir, removed)? else {
        return Ok(0);
    };
    remove(dir, None, removed)
}

/// A killed rustc leaves `s-...-working` beside `s-....lock`. Don't let
/// these occupy one of the retained slots indefinitely. Require both the
/// crate lock and the original session lock, even for very old sessions.
fn collect_abandoned_sessions(dir: &Path, removed: &mut Removed) -> CargoResult<()> {
    const GRACE: Duration = Duration::from_secs(60 * 60);
    for session in read_dirs(dir)? {
        let Some(id) = session
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_suffix("-working"))
            .filter(|s| s.starts_with("s-"))
        else {
            continue;
        };
        if age(mtime(&session)) <= GRACE {
            continue;
        }
        let Some(_inc_lock) = try_lock_incremental(dir, removed)? else {
            return Ok(());
        };
        let lock = dir.join(format!("{id}.lock"));
        let Ok(file) = fs::OpenOptions::new().read(true).write(true).open(&lock) else {
            continue;
        };
        match flock::try_lock_exclusive(&file) {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => continue,
            Err(fs::TryLockError::Error(e)) => return Err(e.into()),
        }
        if super::locking::is_current_lock(&file, &lock)
            && age(newest_mtime_within(&session, GRACE)) > GRACE
        {
            remove(&session, None, removed)?;
        }
    }
    Ok(())
}

fn try_lock_incremental(dir: &Path, removed: &mut Removed) -> CargoResult<Option<fs::File>> {
    let Some(incremental_root) = dir.parent() else {
        return Ok(None);
    };
    let lock_path = incremental_gc_lock_path(incremental_root, crate_name(dir));
    let file = match fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            debug!(
                "build.gc skipping {}: cannot open incremental lock {}: {e}",
                dir.display(),
                lock_path.display()
            );
            removed.skipped_in_use = true;
            return Ok(None);
        }
    };
    match flock::try_lock_exclusive(&file) {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => {
            debug!(
                "build.gc skipping {}: incremental lock in use",
                dir.display()
            );
            removed.skipped_in_use = true;
            return Ok(None);
        }
        Err(fs::TryLockError::Error(e)) => return Err(e.into()),
    }
    Ok(Some(file))
}

/// Removes a directory, returning the bytes freed. Skips build units another
/// Cargo holds the lock of, and incremental dirs whose session a running
/// rustc has locked (`s-*.lock`).
fn remove(path: &Path, package: Option<&Path>, removed: &mut Removed) -> CargoResult<u64> {
    remove_if(path, package, removed, || true)
}

fn remove_if(
    path: &Path,
    package: Option<&Path>,
    removed: &mut Removed,
    eligible: impl FnOnce() -> bool,
) -> CargoResult<u64> {
    let lock_info = if let Some(pkg) = package {
        let lock_path = if pkg == path {
            pkg.join(GC_LOCK_FILE)
        } else {
            let Some(p) = unit_gc_lock_path(pkg, path) else {
                return Ok(0);
            };
            p
        };
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path);
        let file = match file {
            Ok(file) => file,
            // Another Cargo removed the empty package.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(e.into()),
        };
        Some((lock_path, file))
    } else {
        None
    };
    remove_with_file(path, package, removed, lock_info, eligible)
}

/// An absent lock is normal on old units. A lock we saw but could not
/// inspect is not. Enumeration, opening, locking and revalidation must all
/// succeed before deleting anything in this directory.
fn lock_removal_files(dir: &Path) -> CargoResult<Vec<fs::File>> {
    fn published_locks(dir: &Path) -> CargoResult<Vec<PathBuf>> {
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_name() == ".lock" || path.extension().is_some_and(|ext| ext == "lock") {
                anyhow::ensure!(
                    entry.file_type()?.is_file(),
                    "invalid lock {}",
                    path.display()
                );
                paths.push(path);
            }
        }
        paths.sort_unstable();
        Ok(paths)
    }
    let paths = published_locks(dir)?;
    let mut locks = Vec::with_capacity(paths.len());
    for path in &paths {
        let file = fs::File::open(path)?;
        flock::try_lock_exclusive(&file)?;
        locks.push(file);
    }
    anyhow::ensure!(
        paths == published_locks(dir)?
            && paths
                .iter()
                .zip(&locks)
                .all(|(path, file)| super::locking::is_current_lock(file, path)),
        "directory locks changed during collection"
    );
    Ok(locks)
}

fn remove_with_file(
    path: &Path,
    package: Option<&Path>,
    removed: &mut Removed,
    lock_info: Option<(PathBuf, fs::File)>,
    eligible: impl FnOnce() -> bool,
) -> CargoResult<u64> {
    let is_package = package == Some(path);
    let _gc_lock = if let Some((lock_path, file)) = lock_info {
        match flock::try_lock_exclusive(&file) {
            Ok(()) => {
                if !super::locking::is_current_lock(&file, &lock_path) {
                    removed.skipped_in_use = true;
                    return Ok(0);
                }
                Some((lock_path, file))
            }
            Err(fs::TryLockError::WouldBlock) => {
                removed.skipped_in_use = true;
                return Ok(0);
            }
            Err(fs::TryLockError::Error(e)) => return Err(e.into()),
        }
    } else {
        None
    };
    // A builder may have added new-layout units since collection began.
    if is_package && !is_legacy_unit_dir(path) {
        return Ok(0);
    }
    let mut guards = match lock_removal_files(path) {
        Ok(guards) => guards,
        Err(e) => {
            debug!(
                "build.gc skipping {}: cannot verify locks: {e}",
                path.display()
            );
            removed.skipped_in_use = true;
            return Ok(0);
        }
    };
    // Deleting an entire unit also deletes embedded incremental sessions.
    // Their rustc may still hold a session lock after its Cargo has exited.
    if package.is_some() {
        for inc in incremental_dirs(path)? {
            let Some(crate_lock) = try_lock_incremental(&inc, removed)? else {
                return Ok(0);
            };
            guards.push(crate_lock);
            let Ok(session_locks) = lock_removal_files(&inc) else {
                removed.skipped_in_use = true;
                return Ok(0);
            };
            guards.extend(session_locks);
        }
    }
    if !eligible() {
        return Ok(0);
    }
    let mut usage = DiskUsage::default();
    let size = usage.tree(path, None)?;
    debug!("build.gc removing {}", path.display());
    if is_package {
        // Keep GC lock files' inodes stable for builders waiting on them.
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            if !is_gc_lock_file(&entry.file_name()) {
                if entry.file_type()?.is_dir() {
                    paths::remove_dir_all(&entry.path())?;
                } else {
                    paths::remove_file(&entry.path())?;
                }
            }
        }
    } else {
        paths::remove_dir_all(path)?;
        if let Some((ref lock_path, _)) = _gc_lock {
            let _ = fs::remove_file(lock_path);
        }
    }
    if size > 0 {
        removed.count += 1;
        removed.bytes += usage.reclaimable(size);
    }
    Ok(size)
}

/// Removes `--out-dir` links whose unit directory is gone, and hard links to
/// libraries of units that are gone. Keeps the lock files. Runs after the
/// units were removed, as these links would keep their space in use.
fn collect_out_links(profile: &Path) {
    let Ok(entries) = fs::read_dir(profile.join(OUT_LINKS_DIR)) else {
        return;
    };
    let entries = entries.flatten().map(|e| e.path()).collect::<Vec<_>>();
    let is_deps = |p: &&PathBuf| p.extension().is_some_and(|e| e == "deps");
    // Collect dependency links before removing their out-dir links.
    let deps = entries
        .iter()
        .filter(is_deps)
        .map(|dir| (dir, shared_units::collect_dep_links(dir)));
    let links = entries
        .iter()
        .filter(|p| p.is_symlink() && !p.exists())
        .map(|link| (link, shared_units::collect_out_dir_link(link)));
    for (path, result) in deps.chain(links) {
        if let Err(e) = result {
            debug!("build.gc failed to collect {}: {e:#}", path.display());
        }
    }
}

/// The size of a build-dir, counting each linked artifact once.
fn build_dir_size(dir: &Path) -> u64 {
    DiskUsage::default().tree(dir, None).unwrap_or(0)
}

/// The crate name of an `incremental/<crate>-<id>` directory.
fn crate_name(dir: &Path) -> &str {
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
    name.rsplit_once('-').map_or(name, |(krate, _)| krate)
}

fn has_package_content(dir: &Path) -> CargoResult<bool> {
    for entry in fs::read_dir(dir)? {
        if !is_gc_lock_file(&entry?.file_name()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `dir` is an old-layout `build/<pkg>-<16 hex digits>` directory.
fn is_legacy_unit_dir(dir: &Path) -> bool {
    let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    match name.rsplit_once('-') {
        Some((_, hash)) => {
            has_package_content(dir).unwrap_or(true)
                && hash.len() == 16
                && hash.bytes().all(|b| b.is_ascii_hexdigit())
                && !fs::read_dir(dir).is_ok_and(|entries| {
                    entries.flatten().any(|entry| {
                        let name = entry.file_name();
                        let name = name.to_string_lossy();
                        name.len() == 16
                            && name.bytes().all(|b| b.is_ascii_hexdigit())
                            && entry.path().is_dir()
                    })
                })
        }
        None => false,
    }
}

fn read_dirs(dir: &Path) -> CargoResult<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(anyhow::Error::from(e).context(format!("reading {}", dir.display()))),
    };
    let mut dirs = Vec::new();
    for entry in entries {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            dirs.push(entry.path());
        }
    }
    Ok(dirs)
}

/// Modification time, or the epoch if the path does not exist.
fn mtime(path: &Path) -> FileTime {
    fs::metadata(path)
        .map(|m| FileTime::from_last_modification_time(&m))
        .unwrap_or_else(|_| FileTime::zero())
}

fn newest_child_mtime(dir: &Path) -> FileTime {
    let mut newest = mtime(dir);
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            newest = newest.max(mtime(&entry.path()));
        }
    }
    newest
}

/// The newest modification time of `dir` and everything in it, stopping as
/// soon as anything is newer than `max_age`: that is all the caller needs.
fn newest_mtime_within(dir: &Path, max_age: Duration) -> FileTime {
    let mut newest = mtime(dir);
    for entry in walkdir::WalkDir::new(dir).into_iter().flatten() {
        if let Ok(meta) = entry.metadata() {
            newest = newest.max(FileTime::from_last_modification_time(&meta));
        }
        if age(newest) <= max_age {
            break;
        }
    }
    newest
}

fn age(time: FileTime) -> Duration {
    let then = SystemTime::UNIX_EPOCH + Duration::from_secs(time.unix_seconds().max(0) as u64);
    SystemTime::now()
        .duration_since(then)
        .unwrap_or(Duration::ZERO)
}

fn touch(path: &Path, time: FileTime) -> CargoResult<()> {
    if !path.exists() {
        paths::write(path, b"")?;
    }
    filetime::set_file_mtime(path, time)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn stale_gc_files(name: &str) -> (PathBuf, fs::File, fs::File) {
        let pkg = std::env::temp_dir().join(format!("gc-stale-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&pkg);
        fs::create_dir_all(&pkg).unwrap();
        let open = || {
            fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(pkg.join(GC_LOCK_FILE))
                .unwrap()
        };
        let stale = open();
        fs::remove_file(pkg.join(GC_LOCK_FILE)).unwrap();
        fs::remove_dir(&pkg).unwrap();
        fs::create_dir_all(&pkg).unwrap();
        let builder = open();
        flock::lock_shared(&builder).unwrap();
        (pkg, stale, builder)
    }

    #[cfg(unix)]
    fn assert_builder_lock_remains(pkg: &Path, builder: &fs::File) {
        use std::os::unix::fs::MetadataExt;
        let held = builder.metadata().unwrap();
        let current = fs::metadata(pkg.join(GC_LOCK_FILE)).expect("builder lock must remain");
        assert_eq!((held.dev(), held.ino()), (current.dev(), current.ino()));
    }

    #[test]
    #[cfg(unix)]
    fn stale_gc_cannot_drop_empty_package() {
        let (pkg, stale, builder) = stale_gc_files("empty");
        drop_empty_package_with_file(&pkg, stale).unwrap();
        assert_builder_lock_remains(&pkg, &builder);
        let unit = pkg.join("0123456789abcdef");
        fs::create_dir_all(&unit).unwrap();
        fs::write(unit.join("output"), "queued").unwrap();
        let unit_lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(unit_gc_lock_path(&pkg, &unit).unwrap())
            .unwrap();
        flock::lock_shared(&unit_lock).unwrap();
        let mut removed = Removed::default();
        assert_eq!(remove(&unit, Some(&pkg), &mut removed).unwrap(), 0);
        assert!(unit.join("output").exists());
        assert!(removed.skipped_in_use);
        drop(unit_lock);
        drop(builder);
        fs::remove_dir_all(pkg).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn stale_gc_cannot_remove_builder_unit() {
        let pkg = std::env::temp_dir().join(format!("gc-stale-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&pkg);
        fs::create_dir_all(&pkg).unwrap();
        let unit = pkg.join("0123456789abcdef");
        fs::create_dir_all(&unit).unwrap();
        fs::write(unit.join("output"), "queued").unwrap();
        let lock_path = unit_gc_lock_path(&pkg, &unit).unwrap();
        let open = || {
            fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(&lock_path)
                .unwrap()
        };
        let stale = open();
        fs::remove_file(&lock_path).unwrap();
        let builder = open();
        flock::lock_shared(&builder).unwrap();
        let mut removed = Removed::default();
        assert_eq!(
            remove_with_file(
                &unit,
                Some(&pkg),
                &mut removed,
                Some((lock_path.clone(), stale)),
                || true,
            )
            .unwrap(),
            0
        );
        assert!(unit.join("output").exists());
        assert!(removed.skipped_in_use);
        drop(builder);
        fs::remove_dir_all(pkg).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn gc_removes_stale_sibling_while_another_unit_is_locked() {
        let tmp = std::env::temp_dir().join(format!("gc-sibling-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let pkg = tmp.join("debug/build/foo");
        let active = pkg.join("aaaaaaaaaaaaaaaa");
        let stale = pkg.join("bbbbbbbbbbbbbbbb");
        fs::create_dir_all(&active).unwrap();
        fs::create_dir_all(&stale).unwrap();
        fs::write(active.join("output"), "active-payload").unwrap();
        fs::write(stale.join("output"), "stale-payload").unwrap();
        let active_lock_path = unit_gc_lock_path(&pkg, &active).unwrap();
        let active_lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&active_lock_path)
            .unwrap();
        flock::lock_shared(&active_lock).unwrap();

        let settings = GcSettings {
            max_unused: Duration::ZERO,
            max_size: MaxSize::Bytes(0),
            ..GcSettings::default()
        };
        let mut removed = Removed::default();
        let over_budget = collect(
            &tmp,
            &HashSet::default(),
            0,
            FileTime::now(),
            &settings,
            None,
            &mut removed,
        )
        .unwrap();

        // Active unit stays protected while stale sibling in the same package is reclaimed.
        assert!(active.join("output").is_file());
        assert!(!stale.exists());
        assert!(over_budget);
        assert!(removed.skipped_in_use);
        assert!(removed.count >= 1);

        drop(active_lock);
        let mut removed2 = Removed::default();
        let over_budget2 = collect(
            &tmp,
            &HashSet::default(),
            0,
            FileTime::now(),
            &settings,
            None,
            &mut removed2,
        )
        .unwrap();
        assert!(!active.exists());
        assert!(!pkg.exists());
        assert!(!over_budget2);
        assert!(!removed2.skipped_in_use);
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn legacy_unit_dirs() {
        assert!(is_legacy_unit_dir(Path::new(
            "build/nsh-core-0123456789abcdef"
        )));
        assert!(is_legacy_unit_dir(Path::new(
            "build/serde-abcdef0123456789"
        )));
        assert!(!is_legacy_unit_dir(Path::new("build/nsh-core")));
        assert!(!is_legacy_unit_dir(Path::new("build/serde")));
        assert!(!is_legacy_unit_dir(Path::new("build/foo-0123")));
    }

    #[test]
    fn a_package_with_only_its_lock_is_not_a_legacy_unit() {
        let tmp =
            std::env::temp_dir().join(format!("build-dir-gc-lock-only-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let pkg = tmp.join("debug/build/x-0123456789abcdef");
        fs::create_dir_all(&pkg).unwrap();
        fs::write(pkg.join(GC_LOCK_FILE), "").unwrap();
        assert!(!has_package_content(&pkg).unwrap());
        assert!(!is_legacy_unit_dir(&pkg));
        let mut removed = Removed::default();
        assert_eq!(remove(&pkg, Some(&pkg), &mut removed).unwrap(), 0);
        assert_eq!(removed.count, 0);
        assert_eq!(removed.bytes, 0);
        assert!(pkg.join(GC_LOCK_FILE).exists());
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn removing_zero_bytes_is_not_counted() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-zero-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let legacy = tmp.join("debug/build/old-0123456789abcdef");
        fs::create_dir_all(&legacy).unwrap();
        fs::write(legacy.join("output"), "").unwrap();
        let mut removed = Removed::default();
        assert_eq!(remove(&legacy, Some(&legacy), &mut removed).unwrap(), 0);
        assert!(!legacy.join("output").exists());
        assert_eq!(removed.count, 0);
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn dropping_a_vanished_package_is_not_an_error() {
        let tmp =
            std::env::temp_dir().join(format!("build-dir-gc-vanished-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let pkg = tmp.join("debug/build/gone");
        fs::create_dir_all(&tmp).unwrap();
        drop_empty_package(&pkg).unwrap();
        let mut removed = Removed::default();
        assert_eq!(remove(&pkg, Some(&pkg), &mut removed).unwrap(), 0);
        assert!(!pkg.exists());
        fs::create_dir_all(&pkg).unwrap();
        drop_empty_package(&pkg).unwrap();
        assert!(!pkg.exists());
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn gc_preserves_packages_with_legacy_names() {
        for name in ["hold-0123456789abcdef", "build"] {
            let tmp =
                std::env::temp_dir().join(format!("build-dir-gc-name-{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp);
            let pkg = tmp.join("debug/build").join(name);
            let unit = pkg.join("fedcba9876543210");
            fs::create_dir_all(unit.join("fingerprint")).unwrap();
            fs::write(unit.join("fingerprint/invoked.timestamp"), "queued").unwrap();
            let lock = fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(unit_gc_lock_path(&pkg, &unit).unwrap())
                .unwrap();
            flock::lock_shared(&lock).unwrap();
            let settings = GcSettings {
                max_unused: Duration::ZERO,
                max_size: MaxSize::Bytes(0),
                ..GcSettings::default()
            };
            let mut removed = Removed::default();
            let collect = |live: &HashSet<PathBuf>, removed: &mut Removed| {
                collect(&tmp, live, 0, FileTime::now(), &settings, None, removed).unwrap();
            };
            collect(&HashSet::default(), &mut removed);
            assert!(unit.join("fingerprint/invoked.timestamp").is_file());
            // Even a package-level candidate must respect the guard.
            remove(&pkg, Some(&pkg), &mut removed).unwrap();
            assert!(unit.is_dir());
            drop(lock);
            remove(&pkg, Some(&pkg), &mut removed).unwrap();
            assert!(unit.is_dir());
            collect(&HashSet::from_iter([unit.clone()]), &mut removed);
            assert!(unit.is_dir());
            collect(&HashSet::default(), &mut removed);
            assert!(!unit.exists());
            assert!(!pkg.exists());

            let legacy = tmp.join("debug/build/old-0123456789abcdef");
            fs::create_dir_all(legacy.join("out")).unwrap();
            fs::write(legacy.join("output"), "old").unwrap();
            collect(&HashSet::default(), &mut removed);
            assert!(!legacy.join("out").exists());
            assert!(!legacy.join("output").exists());
            assert!(!legacy.exists());
            fs::remove_dir_all(tmp).unwrap();
        }
    }

    #[test]
    fn repeated_gc_removes_empty_packages() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-repeat-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        for name in ["plain", "x-0123456789abcdef"] {
            let pkg = tmp.join("debug/build").join(name);
            fs::create_dir_all(pkg.join("fedcba9876543210")).unwrap();
            fs::write(pkg.join("fedcba9876543210/output"), "old").unwrap();
        }
        let legacy = tmp.join("debug/build/old-0123456789abcdef");
        fs::create_dir_all(&legacy).unwrap();
        fs::write(legacy.join("output"), "old").unwrap();
        let settings = GcSettings {
            max_unused: Duration::ZERO,
            max_size: MaxSize::None,
            ..GcSettings::default()
        };
        for run in 0..3 {
            let mut removed = Removed::default();
            collect(
                &tmp,
                &HashSet::default(),
                0,
                FileTime::now(),
                &settings,
                None,
                &mut removed,
            )
            .unwrap();
            if run > 0 {
                assert_eq!(removed.count, 0);
            }
        }
        assert!(read_dirs(&tmp.join("debug/build")).unwrap().is_empty());
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn tmp_build_paths_have_no_package_lock() {
        for idle in [false, true] {
            let tmp = std::env::temp_dir().join(format!(
                "build-dir-gc-tmp-build-{}-{idle}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&tmp);
            let data = tmp.join("tmp/x/build/data");
            fs::create_dir_all(&data).unwrap();
            fs::write(data.join("output"), "old").unwrap();
            for path in [&data, &data.join("output")] {
                filetime::set_file_mtime(path, days_ago(3)).unwrap();
            }
            let mut removed = Removed::default();
            if idle {
                strip_idle_project(&tmp, Duration::from_secs(24 * 3600), &mut removed).unwrap();
            } else {
                let settings = GcSettings {
                    max_size: MaxSize::None,
                    ..GcSettings::default()
                };
                collect(
                    &tmp,
                    &HashSet::default(),
                    0,
                    FileTime::now(),
                    &settings,
                    None,
                    &mut removed,
                )
                .unwrap();
            }
            assert!(!tmp.join("tmp/x/build").join(GC_LOCK_FILE).exists());
            assert!(!data.exists());
            fs::remove_dir_all(tmp).unwrap();
        }
    }

    #[test]
    fn profile_dirs_of_a_build_dir() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-{}", std::process::id()));
        for dir in [
            "debug/build",
            "release/incremental",
            "aarch64-apple-ios/debug/build",
            "tmp",
        ] {
            fs::create_dir_all(tmp.join(dir)).unwrap();
        }
        let mut found = profile_dirs(&tmp).unwrap();
        found.sort();
        let _ = fs::remove_dir_all(&tmp);
        let rel: Vec<_> = found
            .iter()
            .map(|p| p.strip_prefix(&tmp).unwrap())
            .collect();
        assert_eq!(
            rel,
            [
                Path::new("aarch64-apple-ios/debug"),
                Path::new("debug"),
                Path::new("release")
            ]
        );
    }

    #[test]
    fn idle_projects() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-idle-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let old = FileTime::from_unix_time(FileTime::now().unix_seconds() - 8 * 24 * 3600, 0);
        let project = |name: &str, time: FileTime| {
            let dir = tmp.join(name);
            fs::create_dir_all(dir.join("debug/build/foo/0123456789abcdef")).unwrap();
            for file in ["CACHEDIR.TAG", "debug/.cargo-build-lock"] {
                fs::write(dir.join(file), "").unwrap();
                filetime::set_file_mtime(dir.join(file), time).unwrap();
            }
            for d in [
                "debug/build/foo/0123456789abcdef",
                "debug/build/foo",
                "debug/build",
                "debug",
                "",
            ] {
                filetime::set_file_mtime(dir.join(d), time).unwrap();
            }
            dir
        };
        let idle = project("idle-1", old);
        let recent = project("recent-1", FileTime::now());
        let current = project("current-1", old);
        let locked = project("locked-1", old);
        let checkout_locked = project("checkout-locked-1", old);
        let checkout_lock_file = checkout_locked.join(".cargo-checkout-lock-0123456789abcdef");
        fs::write(&checkout_lock_file, "").unwrap();
        filetime::set_file_mtime(&checkout_lock_file, old).unwrap();
        filetime::set_file_mtime(&checkout_locked, old).unwrap();
        let not_cargo = project("other", old);
        fs::remove_file(not_cargo.join("CACHEDIR.TAG")).unwrap();
        filetime::set_file_mtime(&not_cargo, old).unwrap();
        let interrupted = tmp.join(".gone-1.removing-1");
        fs::create_dir_all(&interrupted).unwrap();
        let lock = fs::File::open(locked.join("debug/.cargo-build-lock")).unwrap();
        flock::lock_shared(&lock).unwrap();
        let checkout_lock = fs::File::open(&checkout_lock_file).unwrap();
        flock::lock_shared(&checkout_lock).unwrap();

        let mut removed = Removed::default();
        let settings = GcSettings {
            projects_max_size: MaxSize::None,
            ..GcSettings::default()
        };
        collect_idle_projects(&tmp, &[current.as_path()], &settings, &mut removed).unwrap();
        drop(lock);
        drop(checkout_lock);
        let left = |d: &Path| d.exists();
        let result = (
            left(&idle),
            left(&recent),
            left(&current),
            left(&locked),
            left(&checkout_locked),
            left(&not_cargo),
            left(&interrupted),
            removed.projects,
        );
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(result, (false, true, true, true, true, true, false, 1));
    }

    /// A project build-dir last built `days` ago, with a unit and an
    /// incremental dir of `bytes` each.
    fn built_project(tmp: &Path, name: &str, days: i64, bytes: usize) -> PathBuf {
        let dir = tmp.join(name);
        let unit = dir.join("debug/build/foo/0123456789abcdef");
        let inc = dir.join("debug/incremental/foo-1abc/s-1");
        fs::create_dir_all(&unit).unwrap();
        fs::create_dir_all(&inc).unwrap();
        fs::write(unit.join("libfoo.rlib"), vec![0u8; bytes]).unwrap();
        fs::write(inc.join("0.o"), vec![0u8; bytes]).unwrap();
        fs::write(dir.join("CACHEDIR.TAG"), "").unwrap();
        fs::write(dir.join(BUILD_SIZES_FILE), "").unwrap();
        filetime::set_file_mtime(dir.join(BUILD_SIZES_FILE), days_ago(days)).unwrap();
        dir
    }

    #[test]
    fn idle_projects_lose_incremental_dirs() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-strip-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let active = built_project(&tmp, "active-1", 0, 10);
        let idle = built_project(&tmp, "idle-1", 2, 10);
        let embedded = idle.join("debug/build/foo/0123456789abcdef/incremental/foo-2abc");
        fs::create_dir_all(&embedded).unwrap();
        fs::write(embedded.join("session"), "data").unwrap();

        let mut removed = Removed::default();
        let settings = GcSettings {
            projects_max_size: MaxSize::None,
            ..GcSettings::default()
        };
        collect_idle_projects(&tmp, &[], &settings, &mut removed).unwrap();
        assert!(!embedded.exists());
        let result = (
            active.join("debug/incremental/foo-1abc").exists(),
            idle.join("debug/incremental/foo-1abc").exists(),
            idle.join("debug/build/foo/0123456789abcdef").exists(),
            // Stripping is not a use: it still ages out in a week.
            age(last_project_use(&idle).unwrap()) > Duration::from_secs(24 * 3600),
            removed.projects,
        );
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(result, (true, false, true, true, 0));
    }

    #[test]
    fn projects_fit_their_limit() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-total-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let size = 64 * 1024;
        let newest = built_project(&tmp, "newest-1", 0, size);
        let middle = built_project(&tmp, "middle-1", 0, size);
        let oldest = built_project(&tmp, "oldest-1", 0, size);
        filetime::set_file_mtime(newest.join(BUILD_SIZES_FILE), hours_ago(7)).unwrap();
        filetime::set_file_mtime(middle.join(BUILD_SIZES_FILE), hours_ago(8)).unwrap();
        filetime::set_file_mtime(oldest.join(BUILD_SIZES_FILE), hours_ago(9)).unwrap();
        let current = built_project(&tmp, "current-1", 5, size);

        let mut removed = Removed::default();
        let settings = GcSettings {
            // Room for two of the three others.
            projects_max_size: MaxSize::Bytes(5 * size as u64),
            ..GcSettings::default()
        };
        collect_idle_projects(&tmp, &[current.as_path()], &settings, &mut removed).unwrap();
        let result = (
            newest.exists(),
            middle.exists(),
            oldest.exists(),
            current.exists(),
            removed.projects,
        );
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(result, (true, true, false, true, 1));
    }

    fn hours_ago(hours: i64) -> FileTime {
        FileTime::from_unix_time(FileTime::now().unix_seconds() - hours * 3600, 0)
    }

    #[test]
    fn recent_projects_stay_unless_the_disk_is_full() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-evict-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let projects = [("old-1", 9), ("recent-1", 2), ("newest-1", 1)].map(|(name, hours)| {
            let dir = built_project(&tmp, name, 0, 1);
            filetime::set_file_mtime(dir.join(BUILD_SIZES_FILE), hours_ago(hours as i64)).unwrap();
            (dir, Duration::from_secs(hours * 3600), 100)
        });
        let left = |projects: &[(PathBuf, Duration, u64)]| {
            projects
                .iter()
                .map(|(d, _, _)| d.exists())
                .collect::<Vec<_>>()
        };

        // Over the limit: only the project not built recently goes.
        let mut removed = Removed::default();
        evict_projects(&tmp, projects.to_vec(), 300, 50, 0, &mut removed).unwrap();
        let over_limit = (left(&projects), removed.projects);

        // Short of free space: recent ones go too, oldest first, until enough.
        evict_projects(&tmp, projects.to_vec(), 200, u64::MAX, 150, &mut removed).unwrap();
        let disk_full = (left(&projects), removed.projects);
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(over_limit, (vec![false, true, true], 1));
        assert_eq!(disk_full, (vec![false, false, false], 3));
    }

    #[test]
    fn links_to_libraries_do_not_count_twice() {
        let tmp = tempfile::tempdir().unwrap();
        let unit = tmp.path().join("debug/build/bar/1/out");
        let links = tmp.path().join("debug").join(OUT_LINKS_DIR).join("t.deps");
        fs::create_dir_all(&unit).unwrap();
        fs::create_dir_all(&links).unwrap();
        fs::write(unit.join("libbar.rlib"), "12345").unwrap();
        fs::hard_link(unit.join("libbar.rlib"), links.join("libbar.rlib")).unwrap();
        let second = unit.parent().unwrap().join("test-bin");
        fs::create_dir_all(&second).unwrap();
        fs::hard_link(unit.join("libbar.rlib"), second.join("libbar.rlib")).unwrap();
        assert_eq!(
            DiskUsage::default()
                .unit_artifacts(unit.parent().unwrap())
                .unwrap(),
            5
        );
        assert_eq!(build_dir_size(tmp.path()), 5);
    }

    #[test]
    fn project_sizes_are_cached_until_the_next_build() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-du-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let dir = built_project(&tmp, "foo-1", 2, 4096);
        let measured = project_size(&dir);
        // Not walked again: a stale cache shows.
        fs::write(dir.join(SIZE_CACHE_FILE), "7").unwrap();
        let cached = project_size(&dir);
        // A build since makes it measure again.
        filetime::set_file_mtime(dir.join(SIZE_CACHE_FILE), days_ago(3)).unwrap();
        let rebuilt = project_size(&dir);
        let _ = fs::remove_dir_all(&tmp);
        assert!(measured >= 2 * 4096, "{measured}");
        assert_eq!(cached, 7);
        // Measured again (now with the cache file in it).
        assert!(rebuilt >= measured && rebuilt < measured + 64, "{rebuilt}");
    }

    #[test]
    fn free_space_kept() {
        let gib = 1024 * 1024 * 1024;
        assert_eq!(min_free_space(100 * gib), 5 * gib);
        assert_eq!(min_free_space(1000 * gib), 20 * gib);
    }

    #[test]
    fn foreign_outputs() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-foreign-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let profile = tmp.join("debug");
        let cross = tmp.join("wasm32-unknown-unknown/debug");
        for p in [&profile, &cross] {
            fs::create_dir_all(p.join("deps")).unwrap();
            fs::write(p.join(".cargo-lock"), "").unwrap();
            fs::write(p.join("deps/libfoo.rlib"), "x").unwrap();
            fs::write(p.join("foo"), "bin").unwrap();
        }
        fs::create_dir_all(profile.join("incremental/foo-1/s-1")).unwrap();
        for f in [
            "deps/libfoo.rlib",
            "deps",
            "incremental/foo-1/s-1",
            "incremental/foo-1",
            "incremental",
        ] {
            filetime::set_file_mtime(profile.join(f), days_ago(1)).unwrap();
        }
        // Written a moment ago: a build may be running.
        let mut removed = Removed::default();
        collect_foreign_outputs(
            &tmp,
            Duration::from_secs(3600),
            DEFAULT_MAX_UNUSED,
            &HashSet::default(),
            &mut removed,
        )
        .unwrap();
        let result = (
            profile.join("deps").exists(),
            profile.join("incremental").exists(),
            profile.join("foo").exists(),
            cross.join("deps").exists(),
            removed.count,
        );
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(result, (false, false, true, true, 2));
    }

    fn days_ago(days: i64) -> FileTime {
        FileTime::from_unix_time(FileTime::now().unix_seconds() - days * 24 * 3600, 0)
    }

    #[test]
    fn superseded_variants() {
        let tmp =
            std::env::temp_dir().join(format!("build-dir-gc-variants-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let unit = |name: &str, variant: Option<&str>| {
            let dir = tmp.join(name);
            fs::create_dir_all(&dir).unwrap();
            if let Some(v) = variant {
                fs::write(dir.join(VARIANT_FILE), v).unwrap();
            }
            dir
        };
        // a: replaced by a newer build two days ago -> removed.
        // b: the newest of variant 1 -> kept.
        // c: replaced, but used within a day -> kept.
        // d: the only unit of variant 2 -> kept.
        // e: no variant recorded (built before) -> kept.
        // f: replaced by g, which this build uses -> removed.
        let units = vec![
            (unit("a", Some("1")), days_ago(3)),
            (unit("b", Some("1")), days_ago(2)),
            (unit("c", Some("3")), FileTime::now()),
            (unit("c2", Some("3")), FileTime::now()),
            (unit("d", Some("2")), days_ago(5)),
            (unit("e", None), days_ago(5)),
            (unit("f", Some("4")), days_ago(2)),
            (unit("g", Some("4")), days_ago(9)),
        ];
        let mut live = HashSet::default();
        live.insert(tmp.join("g"));
        let mut units = units;
        let mut removed = Removed::default();
        let day = Duration::from_secs(24 * 3600);
        remove_superseded_variants(&mut units, None, &live, day, &mut removed).unwrap();
        let mut left: Vec<_> = units
            .iter()
            .map(|(u, _)| u.file_name().unwrap().to_str().unwrap().to_string())
            .collect();
        left.sort();
        let gone = (tmp.join("a").exists(), tmp.join("f").exists());
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(left, ["b", "c", "c2", "d", "e", "g"]);
        assert_eq!(gone, (false, false));
        assert_eq!(removed.count, 2);
    }

    #[cfg(unix)]
    #[test]
    fn orphan_outputs() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-orphans-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let profile = tmp.join("target/debug");
        let unit = tmp.join("build-dir/unit");
        fs::create_dir_all(profile.join("examples")).unwrap();
        fs::create_dir_all(&unit).unwrap();
        fs::write(profile.join(".cargo-lock"), "").unwrap();
        let output = |rel: &str, linked: bool, time: FileTime| {
            let path = profile.join(rel);
            fs::write(&path, "bin").unwrap();
            fs::write(path.with_extension("d"), "").unwrap();
            if linked {
                fs::hard_link(&path, unit.join(rel.replace('/', "-"))).unwrap();
            }
            filetime::set_file_mtime(&path, time).unwrap();
            path
        };
        let orphan = output("examples/old", false, days_ago(3));
        let linked = output("app", true, days_ago(3));
        let recent = output("fresh", false, FileTime::now());
        let not_cargo = profile.join("notes.txt");
        fs::write(&not_cargo, "mine").unwrap();
        filetime::set_file_mtime(&not_cargo, days_ago(3)).unwrap();

        let mut removed = Removed::default();
        let day = Duration::from_secs(24 * 3600);
        collect_orphan_outputs(&profile, day, &mut removed).unwrap();
        let result = (
            orphan.exists(),
            orphan.with_extension("d").exists(),
            linked.exists(),
            recent.exists(),
            not_cargo.exists(),
            removed.count,
        );
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(result, (false, false, true, true, true, 1));
    }

    #[test]
    fn tmp_entries_age_out() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-tmp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("debug/build")).unwrap();
        for (name, time) in [("old", days_ago(3)), ("touched", days_ago(3))] {
            let dir = tmp.join("tmp").join(name).join("deep");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("file"), "").unwrap();
            for p in [
                dir.join("file"),
                dir.clone(),
                dir.parent().unwrap().to_path_buf(),
            ] {
                filetime::set_file_mtime(&p, time).unwrap();
            }
        }
        // A test wrote deep inside it today, next to a stale test dir.
        let stale = tmp.join("tmp/touched/stale");
        fs::create_dir_all(&stale).unwrap();
        fs::write(stale.join("file"), "").unwrap();
        filetime::set_file_mtime(stale.join("file"), days_ago(3)).unwrap();
        filetime::set_file_mtime(&stale, days_ago(3)).unwrap();
        filetime::set_file_mtime(tmp.join("tmp/touched/deep/file"), FileTime::now()).unwrap();

        let mut removed = Removed::default();
        let settings = GcSettings {
            max_size: MaxSize::None,
            ..GcSettings::default()
        };
        collect(
            &tmp,
            &HashSet::default(),
            0,
            FileTime::now(),
            &settings,
            None,
            &mut removed,
        )
        .unwrap();
        let result = (
            tmp.join("tmp/old").exists(),
            tmp.join("tmp/touched/deep/file").exists(),
            stale.exists(),
        );
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(result, (false, true, false));
    }

    #[test]
    fn only_complete_single_checkout_records_allow_supersession() {
        let dir = tempfile::tempdir().unwrap();
        let users = dir.path().join(USERS_FILE);
        assert!(!used_only_by(dir.path(), "ours"));
        for invalid in [b"".as_slice(), b"ours", b"ours\nother\n", b"\xff\n"] {
            fs::write(&users, invalid).unwrap();
            assert!(!used_only_by(dir.path(), "ours"));
        }
        fs::write(&users, "ours\nours\n").unwrap();
        assert!(used_only_by(dir.path(), "ours"));
    }

    #[test]
    fn concurrent_build_sizes_preserve_every_sample() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for bytes in 1..=8 {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    record_build_size(root, bytes, DEFAULT_MAX_UNUSED).unwrap();
                });
            }
        });
        let log = fs::read_to_string(root.join(BUILD_SIZES_FILE)).unwrap();
        let mut sizes: Vec<u64> = log
            .lines()
            .map(|line| line.split_once(' ').unwrap().1.parse().unwrap())
            .collect();
        sizes.sort_unstable();
        assert_eq!(sizes, (1..=8).collect::<Vec<_>>());
    }

    #[test]
    fn project_eviction_rechecks_recency_after_scan() {
        let root = tempfile::tempdir().unwrap();
        let dir = built_project(root.path(), "revived", 10, 42);
        let mut removed = Removed::default();
        let idle = age(last_project_use(&dir).unwrap());
        record_build_size(&dir, 42, DEFAULT_MAX_UNUSED).unwrap();
        assert!(
            !remove_project(
                root.path(),
                &dir,
                Some(DEFAULT_SHARED_MAX_UNUSED),
                &mut removed
            )
            .unwrap()
        );
        evict_projects(
            root.path(),
            vec![(dir.clone(), idle, 42)],
            42,
            0,
            0,
            &mut removed,
        )
        .unwrap();
        assert!(dir.is_dir());
        assert_eq!(removed.projects, 0);
    }

    #[test]
    fn snapshot_gc_respects_lock_grace_and_budget_as_a_whole() {
        let tmp = tempfile::tempdir().unwrap();
        let snapshot = tmp.path().join("tmp/.cargo-test-run-example");
        let bins = snapshot.join("bins");
        fs::create_dir_all(&bins).unwrap();
        let binary = bins.join("test");
        fs::write(&binary, "test binary").unwrap();
        let lock_path = snapshot.join("snapshot.lock");
        let lock = fs::File::create(&lock_path).unwrap();
        flock::lock_exclusive(&lock).unwrap();
        for path in [&binary, &bins] {
            filetime::set_file_mtime(path, days_ago(5)).unwrap();
        }
        let gc = |max_size| {
            let mut removed = Removed::default();
            collect(
                tmp.path(),
                &HashSet::default(),
                0,
                FileTime::now(),
                &GcSettings {
                    max_size,
                    ..GcSettings::default()
                },
                None,
                &mut removed,
            )
            .unwrap();
            removed
        };
        // Fresh parent, stale child. Recursing here would bypass the lock.
        gc(MaxSize::Bytes(0));
        assert!(binary.exists());
        drop(lock);
        gc(MaxSize::Bytes(0));
        assert!(binary.exists(), "fresh orphan needs a grace period");

        // Older than the grace period, younger than max-unused.
        for path in [&snapshot, &lock_path] {
            filetime::set_file_mtime(path, hours_ago(2)).unwrap();
        }
        let lock = fs::OpenOptions::new().write(true).open(&lock_path).unwrap();
        flock::lock_exclusive(&lock).unwrap();
        assert!(gc(MaxSize::Bytes(0)).skipped_in_use);
        assert!(binary.exists());
        drop(lock);
        // Even if the files are old, the first observation after unlock
        // must start a fresh grace period.
        gc(MaxSize::Bytes(0));
        assert!(binary.exists());
        let marker = snapshot.join(ORPHAN_MARKER);
        assert!(marker.is_file());
        filetime::set_file_mtime(&marker, hours_ago(2)).unwrap();
        gc(MaxSize::None);
        assert!(binary.exists());
        assert_eq!(gc(MaxSize::Bytes(0)).count, 1);
        assert!(!snapshot.exists());
        assert!(read_dirs(&tmp.path().join("tmp")).unwrap().is_empty());
    }

    #[test]
    fn staging_and_whole_project_eviction_respect_unlocked_grace() {
        let tmp = tempfile::tempdir().unwrap();
        let project = built_project(tmp.path(), "old", 14, 10);
        let stage = project.join(TEST_STAGING);
        let snapshot = stage.join(".cargo-test-run-interrupted");
        let other = stage.join("unrelated");
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(&other).unwrap();
        let lock = fs::File::create(snapshot.join("snapshot.lock")).unwrap();
        fs::write(snapshot.join("test"), [0u8; 100]).unwrap();
        for path in [
            snapshot.join("snapshot.lock"),
            snapshot.join("test"),
            snapshot.clone(),
        ] {
            filetime::set_file_mtime(path, days_ago(8)).unwrap();
        }
        let mut removed = Removed::default();
        flock::lock_exclusive(&lock).unwrap();
        strip_idle_project(&project, DEFAULT_MAX_UNUSED, &mut removed).unwrap();
        assert!(snapshot.join("test").exists());
        assert!(!snapshot.join(ORPHAN_MARKER).exists());
        drop(lock);
        // Emergency low-disk eviction is also subject to the grace period.
        assert!(!remove_project(tmp.path(), &project, None, &mut removed).unwrap());
        assert!(snapshot.join(ORPHAN_MARKER).is_file());
        assert!(!remove_project(tmp.path(), &project, None, &mut removed).unwrap());
        filetime::set_file_mtime(snapshot.join(ORPHAN_MARKER), hours_ago(2)).unwrap();
        strip_idle_project(&project, DEFAULT_MAX_UNUSED, &mut removed).unwrap();
        assert!(!snapshot.exists());
        assert!(other.exists());
        assert!(remove_project(tmp.path(), &project, None, &mut removed).unwrap());
    }

    #[test]
    fn staging_participates_in_budget_after_grace() {
        let tmp = tempfile::tempdir().unwrap();
        let staging = tmp.path().join(TEST_STAGING);
        let snapshot = staging.join(".cargo-test-run-1");
        fs::create_dir_all(&snapshot).unwrap();
        fs::write(snapshot.join("snapshot.lock"), "").unwrap();
        fs::write(snapshot.join("payload"), [0u8; 100]).unwrap();
        let gc = || {
            collect(
                tmp.path(),
                &HashSet::default(),
                0,
                FileTime::now(),
                &GcSettings {
                    max_size: MaxSize::Bytes(50),
                    ..GcSettings::default()
                },
                None,
                &mut Removed::default(),
            )
            .unwrap()
        };
        assert!(gc());
        assert!(snapshot.exists());
        filetime::set_file_mtime(snapshot.join(ORPHAN_MARKER), hours_ago(2)).unwrap();
        assert!(!gc());
        assert!(!snapshot.exists());
    }

    #[test]
    fn unverified_locks_and_live_embedded_sessions_protect_the_unit() {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path();
        let unit = pkg.join("0123456789abcdef");
        let bad_lock = unit.join("unexpected.lock");
        fs::create_dir_all(&bad_lock).unwrap();
        fs::write(unit.join("output"), "built").unwrap();
        let mut removed = Removed::default();
        assert_eq!(remove(&unit, Some(pkg), &mut removed).unwrap(), 0);
        assert!(removed.skipped_in_use);
        assert!(unit.join("output").is_file());
        fs::remove_dir(&bad_lock).unwrap();
        let inc = unit.join("incremental/foo-1");
        fs::create_dir_all(&inc).unwrap();
        let held = fs::File::create(inc.join("s-1.lock")).unwrap();
        flock::lock_exclusive(&held).unwrap();
        assert_eq!(remove(&unit, Some(pkg), &mut removed).unwrap(), 0);
        assert!(unit.join("output").is_file());
        drop(held);
        assert_eq!(remove(&unit, Some(pkg), &mut removed).unwrap(), 5);
        assert!(!unit.exists());
    }

    #[test]
    fn lru_does_not_credit_links_still_in_the_budget() {
        for limit in [MaxSize::Bytes(100), MaxSize::Auto] {
            let tmp = tempfile::tempdir().unwrap();
            let pkg = tmp.path().join("debug/build/foo");
            let live = pkg.join("1111111111111111");
            let old = pkg.join("2222222222222222");
            let next = pkg.join("3333333333333333");
            for (unit, hours) in [(&live, 0), (&old, 3), (&next, 2)] {
                fs::create_dir_all(unit).unwrap();
                touch(&unit.join(LAST_USE_FILE), hours_ago(hours)).unwrap();
            }
            fs::write(live.join("lib"), [0; 100]).unwrap();
            fs::hard_link(live.join("lib"), old.join("lib")).unwrap();
            fs::write(next.join("lib"), [0; 100]).unwrap();
            let mut removed = Removed::default();
            let over = collect(
                tmp.path(),
                &HashSet::from_iter([live.clone()]),
                50,
                FileTime::now(),
                &GcSettings {
                    max_size: limit,
                    ..GcSettings::default()
                },
                None,
                &mut removed,
            )
            .unwrap();
            assert!(!over);
            assert!(!old.exists() && !next.exists());
            assert!(live.join("lib").exists());
            assert_eq!(removed.bytes, 100);
        }
    }

    #[test]
    fn only_last_link_frees_bytes_even_across_collections() {
        let tmp = tempfile::tempdir().unwrap();
        let first = tmp.path().join("first");
        let last = tmp.path().join("last");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&last).unwrap();
        fs::write(first.join("lib"), [0; 100]).unwrap();
        fs::hard_link(first.join("lib"), first.join("alias")).unwrap();
        fs::hard_link(first.join("lib"), last.join("lib")).unwrap();
        let mut removed = Removed::default();
        remove(&first, None, &mut removed).unwrap();
        assert_eq!(removed.bytes, 0);
        remove(&last, None, &mut removed).unwrap();
        assert_eq!(removed.bytes, 100);
    }

    #[test]
    fn abandoned_sessions_need_both_locks_and_grace() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("foo-123");
        let working = dir.join("s-abc-123-working");
        let committed = dir.join("s-abc-123-final");
        for path in [&working, &committed] {
            fs::create_dir_all(path).unwrap();
        }
        let file = fs::File::create(dir.join("s-abc-123.lock")).unwrap();
        let gc = || collect_abandoned_sessions(&dir, &mut Removed::default()).unwrap();
        gc();
        assert!(working.exists());
        filetime::set_file_mtime(&working, hours_ago(2)).unwrap();
        flock::lock_exclusive(&file).unwrap();
        gc();
        assert!(working.exists());
        drop(file);
        let held = lock_incremental_crate_shared(tmp.path(), "foo").unwrap();
        gc();
        assert!(working.exists());
        drop(held);
        gc();
        assert!(!working.exists());
        assert!(committed.exists());
    }

    #[test]
    fn embedded_incremental_is_separate_from_artifacts() {
        let tmp = tempfile::tempdir().unwrap();
        let profile = tmp.path().join("debug");
        let unit = profile.join("build/foo/0123456789abcdef");
        let inc = unit.join("incremental/foo-123");
        let out = unit.join("out/incremental");
        fs::create_dir_all(&inc).unwrap();
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join("actual-output"), [0; 32]).unwrap();
        fs::write(inc.join("session"), [0; 4096]).unwrap();
        for p in [inc.join("session"), inc.clone()] {
            filetime::set_file_mtime(p, hours_ago(2)).unwrap();
        }
        assert_eq!(DiskUsage::default().unit_artifacts(&unit).unwrap(), 32);
        assert_eq!(DiskUsage::default().profile(&profile, true).unwrap(), 32);
        assert_eq!(DiskUsage::default().profile(&profile, false).unwrap(), 4128);
        let gc = |max_size| {
            let mut removed = Removed::default();
            collect(
                tmp.path(),
                &HashSet::from_iter([unit.clone()]),
                16,
                FileTime::now(),
                &GcSettings {
                    max_size,
                    ..GcSettings::default()
                },
                None,
                &mut removed,
            )
            .unwrap()
        };
        assert!(!gc(MaxSize::Auto));
        assert!(inc.exists());
        let held = lock_incremental_crate_shared(&unit.join("incremental"), "foo").unwrap();
        assert!(gc(MaxSize::Bytes(32)));
        assert!(inc.exists());
        drop(held);
        assert!(!gc(MaxSize::Bytes(32)));
        assert!(!inc.exists());
        assert!(out.join("actual-output").exists());
    }

    #[test]
    fn largest_recent_build() {
        let tmp = std::env::temp_dir().join(format!("build-dir-gc-sizes-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let day = Duration::from_secs(24 * 60 * 60);
        // An entry older than the window no longer counts.
        fs::write(tmp.join(BUILD_SIZES_FILE), "1 999999\n").unwrap();
        assert_eq!(record_build_size(&tmp, 800, day).unwrap(), 800);
        assert_eq!(record_build_size(&tmp, 100, day).unwrap(), 800);
        assert_eq!(record_build_size(&tmp, 900, day).unwrap(), 900);
        let lines = fs::read_to_string(tmp.join(BUILD_SIZES_FILE)).unwrap();
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(lines.lines().count(), 3);
    }

    #[test]
    fn auto_budget_preserves_hot_incremental_dirs() {
        let tmp =
            std::env::temp_dir().join(format!("build-dir-gc-auto-inc-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let stale_unit = tmp.join("debug/build/game/aaaaaaaaaaaaaaaa");
        let hot_inc = tmp.join("debug/incremental/game-1111");
        fs::create_dir_all(&stale_unit).unwrap();
        fs::create_dir_all(&hot_inc).unwrap();
        fs::write(stale_unit.join("libgame.rlib"), vec![0u8; 4096]).unwrap();
        fs::write(stale_unit.join(LAST_USE_FILE), "").unwrap();
        fs::write(hot_inc.join("s-session"), vec![0u8; 65536]).unwrap();
        let old = hours_ago(1);
        filetime::set_file_mtime(stale_unit.join("libgame.rlib"), old).unwrap();
        filetime::set_file_mtime(stale_unit.join(LAST_USE_FILE), old).unwrap();
        filetime::set_file_mtime(&stale_unit, old).unwrap();
        filetime::set_file_mtime(hot_inc.join("s-session"), old).unwrap();
        filetime::set_file_mtime(&hot_inc, old).unwrap();

        // Auto budget (`largest_build = 100` -> 200 bytes) evicts the oversized
        // stale unit, but does NOT evict the hot incremental dir bounded by
        // `keep_incremental` and `max_unused`.
        let mut removed = Removed::default();
        let settings = GcSettings {
            max_size: MaxSize::Auto,
            ..GcSettings::default()
        };
        collect(
            &tmp,
            &HashSet::default(),
            100,
            FileTime::now(),
            &settings,
            None,
            &mut removed,
        )
        .unwrap();
        assert!(
            !stale_unit.exists(),
            "stale artifact unit should be evicted"
        );
        assert!(hot_inc.exists(), "hot incremental dir must survive Auto GC");

        // An explicit byte cap still enforces the hard total limit across
        // incremental directories as well.
        let mut removed2 = Removed::default();
        let hard_settings = GcSettings {
            max_size: MaxSize::Bytes(0),
            ..GcSettings::default()
        };
        collect(
            &tmp,
            &HashSet::default(),
            100,
            FileTime::now(),
            &hard_settings,
            None,
            &mut removed2,
        )
        .unwrap();
        assert!(
            !hot_inc.exists(),
            "explicit max-size=0 should still reclaim incremental dir"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[test]
    fn remove_dangling_out_links_keeps_lock_file_and_skips_locked() {
        use std::os::unix::fs::MetadataExt;

        let tmp =
            std::env::temp_dir().join(format!("build-dir-gc-out-lock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let out_dir = tmp.join(OUT_LINKS_DIR);
        fs::create_dir_all(&out_dir).unwrap();
        let link = out_dir.join("game-deadbeef");
        let lock_path = link.with_extension("lock");
        std::os::unix::fs::symlink(tmp.join("nonexistent-unit"), &link).unwrap();
        let lock_file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        let orig_ino = lock_file.metadata().unwrap().ino();

        // While locked by a builder, GC skips removing the link and lock.
        flock::lock_exclusive(&lock_file).unwrap();
        collect_out_links(&tmp);
        assert!(
            link.is_symlink(),
            "locked dangling link must not be removed"
        );
        assert!(lock_path.is_file());

        // Once unlocked, GC removes the dangling symlink but keeps the lock
        // file inode stable.
        drop(lock_file);
        collect_out_links(&tmp);
        assert!(
            !link.is_symlink(),
            "unlocked dangling link should be removed"
        );
        assert!(
            lock_path.is_file(),
            "lock file must remain for inode stability"
        );
        assert_eq!(fs::metadata(&lock_path).unwrap().ino(), orig_ino);
        let _ = fs::remove_dir_all(&tmp);
    }
}
